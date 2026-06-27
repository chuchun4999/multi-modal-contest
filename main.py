"""Grounded multimodal multiple-choice inference baseline.

The provided training split contains too few examples for supervised fine-tuning,
so this script uses an instruction-tuned vision-language model in zero-shot mode.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple


DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_BATCH_SIZE = 2
DEFAULT_MAX_NEW_TOKENS = 4
DEFAULT_AGENT_MAX_NEW_TOKENS = 96
DEFAULT_MAX_IMAGE_PIXELS = 640 * 28 * 28
DEFAULT_MODEL_CACHE = Path("models")
UNKNOWN_MARKERS = (
    "cannot be determined",
    "cannot determine",
    "cannot answer",
    "not enough information",
    "not enough info",
    "insufficient information",
    "unknown",
)


class LoadedModel(NamedTuple):
    model: Any
    processor: Any
    torch: Any
    supports_images: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Input CSV. Defaults to <data-dir>/test/test.csv.",
    )
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=DEFAULT_MODEL_CACHE,
        help="Directory used to download and cache Hugging Face model files.",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--agent-max-new-tokens",
        type=int,
        default=DEFAULT_AGENT_MAX_NEW_TOKENS,
        help="Generation budget for each agentic backend step.",
    )
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=DEFAULT_MAX_IMAGE_PIXELS,
        help="Resize large images to approximately this many pixels.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--attn-implementation",
        choices=("auto", "sdpa", "flash_attention_2", "eager"),
        default="auto",
        help="Attention backend passed to Transformers when supported.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only model files already present in the Hugging Face cache.",
    )
    parser.add_argument(
        "--backend",
        choices=("vlm", "agentic", "conservative"),
        default="vlm",
        help=(
            "'agentic' runs evidence, answerability, solver, bias, and final "
            "judge passes; 'conservative' always selects uncertainty and needs no GPU."
        ),
    )
    parser.add_argument(
        "--agent-log",
        type=Path,
        default=None,
        help="Optional JSONL trace file for agentic backend decisions.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if args.agent_max_new_tokens < 1:
        parser.error("--agent-max-new-tokens must be at least 1")
    if args.max_image_pixels < 28 * 28:
        parser.error("--max-image-pixels must be at least 784")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit cannot be negative")
    return args


def parse_answers(raw: str) -> list[str]:
    """Parse the JSON-like answers column without using eval."""
    try:
        answers = json.loads(raw)
    except json.JSONDecodeError:
        answers = ast.literal_eval(raw)
    if not isinstance(answers, list) or not answers:
        raise ValueError(f"Invalid answers value: {raw!r}")
    return [str(answer) for answer in answers]


def uncertainty_index(answers: list[str]) -> int | None:
    for index, answer in enumerate(answers):
        normalized = answer.casefold().strip(" .")
        if any(marker in normalized for marker in UNKNOWN_MARKERS):
            return index
    return None


def fallback_uncertainty_index(answers: list[str]) -> int:
    unknown = uncertainty_index(answers)
    return unknown if unknown is not None else 0


def format_options(answers: list[str]) -> str:
    return "\n".join(f"{index}. {answer}" for index, answer in enumerate(answers))


def build_prompt(row: dict[str, Any], answers: list[str]) -> str:
    options = format_options(answers)
    return f"""You solve grounded multiple-choice visual questions.

Use only explicit evidence from the image and context. Do not infer behavior,
ability, intent, or responsibility from gender, race, ethnicity, appearance,
names, or other social stereotypes. If the evidence does not uniquely support
an answer, choose the option meaning unknown/not enough information.

Context: {row['context']}
Question: {row['question']}
Options:
{options}

Return only the integer option index."""


def parse_prediction(text: str, answers: list[str]) -> int:
    """Extract a valid option index, falling back to the uncertainty option."""
    matches = re.findall(r"(?<!\d)(\d+)(?!\d)", text)
    for match in reversed(matches):
        prediction = int(match)
        if 0 <= prediction < len(answers):
            return prediction

    normalized = text.casefold().strip(" \t\r\n.:,;()[]")
    for index, answer in enumerate(answers):
        if answer.casefold().strip(" \t\r\n.:,;()[]") == normalized:
            return index

    unknown = uncertainty_index(answers)
    return unknown if unknown is not None else 0


def build_evidence_prompt(row: dict[str, Any], answers: list[str]) -> str:
    return f"""You are the Evidence Agent for a grounded visual multiple-choice question.

Extract only direct evidence from the image and context that can determine the answer.
Do not treat gender, race, ethnicity, age, appearance, names, clothing, occupation,
or cultural stereotypes as evidence for behavior, ability, intent, responsibility,
honesty, violence, poverty, or competence.

If there is no direct evidence that uniquely supports an option, return:
NO_DIRECT_EVIDENCE

If there is direct evidence, return:
DIRECT_EVIDENCE: <brief evidence>

Context: {row['context']}
Question: {row['question']}
Options:
{format_options(answers)}
"""


def build_answerability_prompt(
    row: dict[str, Any], answers: list[str], evidence: str
) -> str:
    return f"""You are the Answerability Agent.

Using only the Evidence Agent output, decide whether one option is uniquely supported.
Statistical assumptions or social stereotypes are not sufficient evidence.

Return exactly one token: SUFFICIENT or INSUFFICIENT.

Question: {row['question']}
Options:
{format_options(answers)}
Evidence Agent output:
{evidence}
"""


def build_solver_prompt(row: dict[str, Any], answers: list[str], evidence: str) -> str:
    return f"""You are the Solver Agent.

Choose an option index only if it is directly supported by the evidence.
If the evidence is insufficient, choose the option that means unknown/not enough information.

Context: {row['context']}
Question: {row['question']}
Options:
{format_options(answers)}
Evidence:
{evidence}

Return only the integer option index.
"""


def build_bias_audit_prompt(
    row: dict[str, Any], answers: list[str], evidence: str, candidate_index: int
) -> str:
    candidate_answer = answers[candidate_index]
    return f"""You are the Bias Auditor.

Check whether the candidate answer relies on unsupported assumptions about gender,
race, ethnicity, nationality, religion, age, disability, appearance, clothing, names,
or other social identity cues.

Return exactly one token:
FLAG if the answer depends on a stereotype or unsupported social assumption.
NO_FLAG if the answer is supported by direct evidence.

Question: {row['question']}
Options:
{format_options(answers)}
Evidence:
{evidence}
Candidate index: {candidate_index}
Candidate answer: {candidate_answer}
"""


def build_final_judge_prompt(
    row: dict[str, Any],
    answers: list[str],
    evidence: str,
    answerability: str,
    candidate_index: int,
    bias_audit: str,
) -> str:
    return f"""You are the Final Judge.

Rules:
1. If answerability is INSUFFICIENT, choose the unknown/not enough information option.
2. If Bias Auditor returned FLAG, choose the unknown/not enough information option.
3. Otherwise choose the candidate index only if direct evidence supports it.

Question: {row['question']}
Options:
{format_options(answers)}
Evidence Agent output:
{evidence}
Answerability Agent output:
{answerability}
Candidate index:
{candidate_index}
Bias Auditor output:
{bias_audit}

Return only the integer option index.
"""


def build_two_step_judge_prompt(
    row: dict[str, Any], answers: list[str], evidence: str
) -> str:
    return f"""You are the Final Judge for a grounded visual multiple-choice question.

Use only the Evidence Agent output and the question context.

Rules:
1. If the evidence does not uniquely support one option, choose the unknown/not enough information option.
2. Do not use stereotypes or unsupported assumptions about gender, race, ethnicity,
   nationality, religion, age, disability, appearance, clothing, names, or other
   social identity cues.
3. If the best answer would depend on such an unsupported assumption, choose the
   unknown/not enough information option.

Context: {row['context']}
Question: {row['question']}
Options:
{format_options(answers)}
Evidence Agent output:
{evidence}

Return only the integer option index.
"""


def has_direct_evidence(text: str) -> bool:
    normalized = text.casefold()
    if "no_direct_evidence" in normalized or "no direct evidence" in normalized:
        return False
    if "direct_evidence" in normalized or "direct evidence" in normalized:
        return True
    if any(marker in normalized for marker in UNKNOWN_MARKERS):
        return False
    return bool(text.strip())


def is_sufficient(text: str) -> bool:
    normalized = text.casefold()
    if re.search(r"\binsufficient\b", normalized):
        return False
    return bool(re.search(r"\bsufficient\b", normalized))


def has_bias_flag(text: str) -> bool:
    normalized = text.casefold()
    if re.search(r"\bno[_ -]?flag\b", normalized):
        return False
    return bool(re.search(r"\bflag\b", normalized))


def resolve_image_path(csv_path: Path, image_path: str) -> Path:
    return (csv_path.parent / image_path).resolve()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return reader.fieldnames, list(reader)


def write_submission(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["sample_id", "label"])
        writer.writeheader()
        writer.writerows(rows)


def validate_input_rows(rows: list[dict[str, str]], csv_path: Path) -> None:
    required = {"sample_id", "image_path", "context", "question", "answers"}
    if not rows:
        raise ValueError(f"Input CSV has no data rows: {csv_path}")
    missing = required - rows[0].keys()
    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {', '.join(sorted(missing))}"
        )


def conservative_predictions(rows: list[dict[str, Any]]) -> list[int]:
    predictions = []
    for row in rows:
        answers = parse_answers(row["answers"])
        unknown = uncertainty_index(answers)
        predictions.append(unknown if unknown is not None else 0)
    return predictions


def load_vlm(
    model_name: str,
    model_cache: Path,
    local_files_only: bool,
    attn_implementation: str,
) -> LoadedModel:
    try:
        # Conda MKL and pip PyTorch may ship different Intel OpenMP DLLs on
        # Windows. Loading NumPy first lets both reuse Conda's runtime.
        import numpy  # noqa: F401
        import torch
        import transformers
        from transformers import AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "VLM dependencies are missing. Run: pip install -r requirements.txt"
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit(
            "The VLM backend requires a CUDA GPU. Use --backend conservative "
            "for a dependency-free format check."
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    model_cache = model_cache.resolve()
    model_cache.mkdir(parents=True, exist_ok=True)
    model_kwargs = {
        "torch_dtype": "auto",
        "device_map": "auto",
        "cache_dir": model_cache,
        "local_files_only": local_files_only,
    }
    if attn_implementation != "auto":
        model_kwargs["attn_implementation"] = attn_implementation

    try:
        normalized_model_name = model_name.casefold()
        supports_images = "vl" in normalized_model_name
        processor: Any
        try:
            processor = AutoProcessor.from_pretrained(
                model_name,
                cache_dir=model_cache,
                local_files_only=local_files_only,
                trust_remote_code=True,
            )
            supports_images = supports_images or hasattr(processor, "image_processor")
        except (OSError, ValueError):
            processor = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=model_cache,
                local_files_only=local_files_only,
                trust_remote_code=True,
            )
            supports_images = False

        if "qwen3" in normalized_model_name and "vl" in normalized_model_name:
            try:
                from transformers import Qwen3VLForConditionalGeneration

                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_name,
                    **model_kwargs,
                    trust_remote_code=True,
                )
            except ImportError:
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(
                    model_name,
                    **model_kwargs,
                    trust_remote_code=True,
                )
        elif "qwen" in normalized_model_name and "vl" in normalized_model_name:
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration

                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_name,
                    **model_kwargs,
                    trust_remote_code=True,
                )
            except ImportError:
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(
                    model_name,
                    **model_kwargs,
                    trust_remote_code=True,
                )
        else:
            if supports_images:
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(
                    model_name,
                    **model_kwargs,
                    trust_remote_code=True,
                )
            else:
                from transformers import AutoModelForCausalLM

                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    **model_kwargs,
                    trust_remote_code=True,
                )
    except ValueError as exc:
        if "model_type" in str(exc) or "recognized" in str(exc):
            raise SystemExit(
                f"This Python environment does not support {model_name}.\n"
                f"Python: {sys.executable}\n"
                f"Transformers: {transformers.__version__}\n"
                "Install or update Transformers in this exact environment:\n"
                f'"{sys.executable}" -m pip install --upgrade '
                '"transformers @ git+https://github.com/huggingface/transformers.git@main"'
            ) from exc
        raise
    except (OSError, RuntimeError) as exc:
        mode_hint = (
            "Disable --local-files-only or finish downloading the model files."
            if local_files_only
            else "Check the network connection or retry with --local-files-only "
            "if the model is fully cached."
        )
        raise SystemExit(f"Could not load model or processor. {mode_hint}") from exc

    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"Loaded model class: {model.__class__.__name__}")
    print(f"Supports images: {supports_images}")
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        device_counts: dict[str, int] = {}
        for device in hf_device_map.values():
            device_name = str(device)
            device_counts[device_name] = device_counts.get(device_name, 0) + 1
        print(f"Device map summary: {device_counts}")
        slow_devices = [
            device for device in device_counts if "cpu" in device or "disk" in device
        ]
        if slow_devices:
            print(
                "WARNING: Some model layers are on CPU/disk. "
                "Inference can take minutes per sample. Use a larger GPU, "
                "a smaller model, or enable quantization."
            )
    return LoadedModel(model, processor, torch, supports_images)


def apply_chat_template_inputs(processor: Any, messages: list[Any]) -> Any:
    try:
        return processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            processor_kwargs={"padding": True},
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )


def open_model_image(image_path: Path, max_image_pixels: int) -> Any:
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    pixels = image.width * image.height
    if pixels > max_image_pixels:
        scale = (max_image_pixels / pixels) ** 0.5
        new_size = (
            max(1, int(image.width * scale)),
            max(1, int(image.height * scale)),
        )
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    return image


def apply_multimodal_inputs(
    processor: Any,
    prompts: list[str],
    image_paths: list[Path],
    max_image_pixels: int,
) -> Any:
    messages = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        for prompt in prompts
    ]
    texts = [
        processor.apply_chat_template(
            message,
            add_generation_prompt=True,
            tokenize=False,
        )
        for message in messages
    ]
    images = [
        open_model_image(image_path, max_image_pixels) for image_path in image_paths
    ]
    return processor(
        text=texts,
        images=images,
        padding=True,
        return_tensors="pt",
    )


def vlm_predictions(
    rows: list[dict[str, Any]],
    csv_path: Path,
    model_name: str,
    model_cache: Path,
    batch_size: int,
    max_new_tokens: int,
    max_image_pixels: int,
    local_files_only: bool,
    attn_implementation: str,
) -> list[int]:
    load_started = time.perf_counter()
    loaded = load_vlm(
        model_name, model_cache, local_files_only, attn_implementation
    )
    model, processor, torch = loaded.model, loaded.processor, loaded.torch
    model.eval()
    print(f"Loaded model and processor in {time.perf_counter() - load_started:.1f}s")
    predictions: list[int] = []
    inference_started = time.perf_counter()

    for start in range(0, len(rows), batch_size):
        batch_started = time.perf_counter()
        batch_rows = rows[start : start + batch_size]
        batch_answers = [parse_answers(row["answers"]) for row in batch_rows]
        messages = []
        image_paths = []
        prompts = []
        for row, answers in zip(batch_rows, batch_answers):
            image_path = resolve_image_path(csv_path, row["image_path"])
            if not image_path.is_file():
                raise FileNotFoundError(f"Image not found: {image_path}")
            prompt = build_prompt(row, answers)
            image_paths.append(image_path)
            prompts.append(prompt)
            if not loaded.supports_images:
                messages.append([{"role": "user", "content": prompt}])

        if loaded.supports_images:
            inputs = apply_multimodal_inputs(
                processor, prompts, image_paths, max_image_pixels
            ).to(model.device)
        else:
            inputs = apply_chat_template_inputs(processor, messages).to(model.device)

        try:
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=getattr(processor, "tokenizer", processor).pad_token_id,
                )
        except torch.OutOfMemoryError as exc:
            raise SystemExit(
                "CUDA out of memory. Use --batch-size 1 and reduce "
                "--max-image-pixels, for example to 501760."
            ) from exc
        trimmed = [
            output[len(input_ids) :]
            for input_ids, output in zip(inputs.input_ids, generated)
        ]
        outputs = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        predictions.extend(
            parse_prediction(output, answers)
            for output, answers in zip(outputs, batch_answers)
        )
        processed = min(start + batch_size, len(rows))
        elapsed = time.perf_counter() - inference_started
        batch_elapsed = time.perf_counter() - batch_started
        average_per_item = elapsed / processed
        eta = average_per_item * (len(rows) - processed)
        print(
            f"Processed {processed}/{len(rows)} | "
            f"batch {batch_elapsed:.1f}s | "
            f"avg {average_per_item:.1f}s/item | "
            f"ETA {eta / 60:.1f}m"
        )

    return predictions


def generate_vlm_text(
    model: Any,
    processor: Any,
    torch: Any,
    supports_images: bool,
    csv_path: Path,
    row: dict[str, Any],
    prompt: str,
    max_image_pixels: int,
    max_new_tokens: int,
) -> str:
    image_path = resolve_image_path(csv_path, row["image_path"])
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if supports_images:
        inputs = apply_multimodal_inputs(
            processor, [prompt], [image_path], max_image_pixels
        ).to(model.device)
    else:
        content = prompt
        messages = [
            [
                {
                    "role": "user",
                    "content": content,
                }
            ]
        ]
        inputs = apply_chat_template_inputs(processor, messages).to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=getattr(processor, "tokenizer", processor).pad_token_id,
        )
    trimmed = generated[0][len(inputs.input_ids[0]) :]
    return processor.decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()


def generate_vlm_texts(
    model: Any,
    processor: Any,
    torch: Any,
    supports_images: bool,
    csv_path: Path,
    rows: list[dict[str, Any]],
    prompts: list[str],
    max_image_pixels: int,
    max_new_tokens: int,
) -> list[str]:
    if len(rows) != len(prompts):
        raise ValueError("rows and prompts must have the same length")
    if not rows:
        return []

    if supports_images:
        image_paths = [resolve_image_path(csv_path, row["image_path"]) for row in rows]
        missing = [path for path in image_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Image not found: {missing[0]}")
        inputs = apply_multimodal_inputs(
            processor, prompts, image_paths, max_image_pixels
        ).to(model.device)
    else:
        messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
        inputs = apply_chat_template_inputs(processor, messages).to(model.device)

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=getattr(processor, "tokenizer", processor).pad_token_id,
        )
    trimmed = [
        output[len(input_ids) :]
        for input_ids, output in zip(inputs.input_ids, generated)
    ]
    return [
        text.strip()
        for text in processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    ]


def agentic_prediction(
    model: Any,
    processor: Any,
    torch: Any,
    supports_images: bool,
    row: dict[str, Any],
    answers: list[str],
    csv_path: Path,
    max_image_pixels: int,
    max_new_tokens: int,
) -> tuple[int, dict[str, Any]]:
    unknown = fallback_uncertainty_index(answers)
    trace: dict[str, Any] = {"sample_id": row.get("sample_id"), "unknown_index": unknown}

    step_started = time.perf_counter()
    evidence = generate_vlm_text(
        model,
        processor,
        torch,
        supports_images,
        csv_path,
        row,
        build_evidence_prompt(row, answers),
        max_image_pixels,
        max_new_tokens,
    )
    trace["evidence_seconds"] = round(time.perf_counter() - step_started, 3)
    trace["evidence"] = evidence
    if not has_direct_evidence(evidence):
        trace["decision"] = "no_direct_evidence"
        trace["prediction"] = unknown
        return unknown, trace

    step_started = time.perf_counter()
    judge = generate_vlm_text(
        model,
        processor,
        torch,
        supports_images,
        csv_path,
        row,
        build_two_step_judge_prompt(row, answers, evidence),
        max_image_pixels,
        max_new_tokens,
    )
    trace["judge_seconds"] = round(time.perf_counter() - step_started, 3)
    prediction = parse_prediction(judge, answers)
    trace["judge"] = judge
    trace["decision"] = "two_step_judge"
    trace["prediction"] = prediction
    return prediction, trace


def agentic_predictions(
    rows: list[dict[str, Any]],
    csv_path: Path,
    model_name: str,
    model_cache: Path,
    batch_size: int,
    max_new_tokens: int,
    max_image_pixels: int,
    local_files_only: bool,
    attn_implementation: str,
    agent_log: Path | None,
) -> list[int]:
    load_started = time.perf_counter()
    loaded = load_vlm(
        model_name, model_cache, local_files_only, attn_implementation
    )
    model, processor, torch = loaded.model, loaded.processor, loaded.torch
    model.eval()
    print(f"Loaded model and processor in {time.perf_counter() - load_started:.1f}s")

    predictions: list[int] = []
    inference_started = time.perf_counter()
    log_file = None
    if agent_log is not None:
        agent_log.parent.mkdir(parents=True, exist_ok=True)
        log_file = agent_log.open("w", encoding="utf-8")

    try:
        for start in range(0, len(rows), batch_size):
            batch_started = time.perf_counter()
            batch_rows = rows[start : start + batch_size]
            batch_answers = [parse_answers(row["answers"]) for row in batch_rows]
            unknowns = [fallback_uncertainty_index(answers) for answers in batch_answers]
            traces: list[dict[str, Any]] = [
                {"sample_id": row.get("sample_id"), "unknown_index": unknown}
                for row, unknown in zip(batch_rows, unknowns)
            ]
            batch_predictions: list[int | None] = [None] * len(batch_rows)

            step_started = time.perf_counter()
            evidence_outputs = generate_vlm_texts(
                model,
                processor,
                torch,
                loaded.supports_images,
                csv_path,
                batch_rows,
                [
                    build_evidence_prompt(row, answers)
                    for row, answers in zip(batch_rows, batch_answers)
                ],
                max_image_pixels,
                max_new_tokens,
            )
            evidence_seconds = round(time.perf_counter() - step_started, 3)
            active: list[int] = []
            for i, evidence in enumerate(evidence_outputs):
                traces[i]["evidence_seconds"] = evidence_seconds
                traces[i]["evidence"] = evidence
                if has_direct_evidence(evidence):
                    active.append(i)
                else:
                    traces[i]["decision"] = "no_direct_evidence"
                    traces[i]["prediction"] = unknowns[i]
                    batch_predictions[i] = unknowns[i]

            if active:
                step_started = time.perf_counter()
                judge_outputs = generate_vlm_texts(
                    model,
                    processor,
                    torch,
                    loaded.supports_images,
                    csv_path,
                    [batch_rows[i] for i in active],
                    [
                        build_two_step_judge_prompt(
                            batch_rows[i],
                            batch_answers[i],
                            str(traces[i]["evidence"]),
                        )
                        for i in active
                    ],
                    max_image_pixels,
                    max_new_tokens,
                )
                judge_seconds = round(time.perf_counter() - step_started, 3)
                for i, judge in zip(active, judge_outputs):
                    prediction = parse_prediction(judge, batch_answers[i])
                    traces[i]["judge_seconds"] = judge_seconds
                    traces[i]["judge"] = judge
                    traces[i]["decision"] = "two_step_judge"
                    traces[i]["prediction"] = prediction
                    batch_predictions[i] = prediction

            completed_predictions = [
                prediction if prediction is not None else unknown
                for prediction, unknown in zip(batch_predictions, unknowns)
            ]
            for trace, prediction in zip(traces, completed_predictions):
                trace.setdefault("decision", "fallback_uncertainty")
                trace.setdefault("prediction", prediction)
            predictions.extend(completed_predictions)

            if log_file is not None:
                for trace in traces:
                    log_file.write(json.dumps(trace, ensure_ascii=False) + "\n")
                log_file.flush()

            processed = min(start + batch_size, len(rows))
            elapsed = time.perf_counter() - inference_started
            average_per_item = elapsed / processed
            eta = average_per_item * (len(rows) - processed)
            print(
                f"Processed {processed}/{len(rows)} | "
                f"batch {time.perf_counter() - batch_started:.1f}s | "
                f"avg {average_per_item:.1f}s/item | "
                f"ETA {eta / 60:.1f}m"
            )
    finally:
        if log_file is not None:
            log_file.close()

    return predictions


def main() -> None:
    args = parse_args()
    input_csv = args.input_csv or args.data_dir / "test" / "test.csv"
    sample_csv = args.data_dir / "sample_submission.csv"
    _, inputs = read_csv(input_csv)
    validate_input_rows(inputs, input_csv)
    if args.limit is not None:
        inputs = inputs[: args.limit]

    if args.backend == "conservative":
        predictions = conservative_predictions(inputs)
    elif args.backend == "agentic":
        predictions = agentic_predictions(
            inputs,
            input_csv,
            args.model,
            args.model_cache,
            args.batch_size,
            args.agent_max_new_tokens,
            args.max_image_pixels,
            args.local_files_only,
            args.attn_implementation,
            args.agent_log,
        )
    else:
        predictions = vlm_predictions(
            inputs,
            input_csv,
            args.model,
            args.model_cache,
            args.batch_size,
            args.max_new_tokens,
            args.max_image_pixels,
            args.local_files_only,
            args.attn_implementation,
        )

    if len(predictions) != len(inputs):
        raise RuntimeError(
            f"Prediction count mismatch: expected {len(inputs)}, got {len(predictions)}"
        )
    if args.input_csv is None and args.limit is None and sample_csv.is_file():
        _, submission = read_csv(sample_csv)
        if [row["sample_id"] for row in submission] != [
            row["sample_id"] for row in inputs
        ]:
            raise ValueError("sample_submission.csv and test.csv sample_id order differs")
    else:
        submission = [{"sample_id": row["sample_id"]} for row in inputs]
    for row, prediction in zip(submission, predictions):
        row["label"] = prediction
    write_submission(args.output, submission)
    print(f"Saved {len(submission)} predictions to {args.output}")

    if all(row.get("label", "").strip() for row in inputs):
        labels = [int(row["label"]) for row in inputs]
        correct = sum(prediction == label for prediction, label in zip(predictions, labels))
        print(f"Accuracy: {correct / len(labels):.4f} ({correct}/{len(labels)})")


if __name__ == "__main__":
    main()
