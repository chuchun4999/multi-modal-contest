"""Run an inference job and stop or delete its RunPod Pod after verified success."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


WORKSPACE = Path(os.environ.get("RUNPOD_WORKSPACE", "/workspace")).resolve()


def option_is_set(args: list[str], option: str) -> bool:
    return option in args or any(arg.startswith(f"{option}=") for arg in args)


def option_value(args: list[str], option: str, default: str) -> str:
    for index, arg in enumerate(args):
        if arg == option and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(f"{option}="):
            return arg.split("=", 1)[1]
    return default


def env_bool(name: str, default: bool = False) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    return raw_value.casefold().strip() in {"1", "true", "yes", "on"}


def workspace_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = WORKSPACE / path
    return path.resolve()


def validate_paths() -> None:
    if not WORKSPACE.is_dir():
        raise SystemExit("Workspace path is missing: /workspace")

    required = {
        "data directory": workspace_path(os.environ["RUNPOD_DATA_DIR"]),
    }
    missing = [f"{label}: {path}" for label, path in required.items() if not path.exists()]
    if missing:
        raise SystemExit(
            "Required Network Volume paths are missing:\n- " + "\n- ".join(missing)
        )


def validate_output(path: Path) -> None:
    try:
        path.relative_to(WORKSPACE.resolve())
    except ValueError as exc:
        raise SystemExit(
            f"Refusing to terminate Pod: output is outside /workspace: {path}"
        ) from exc

    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Refusing to terminate Pod: output CSV is missing or empty: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["sample_id", "label"] or next(reader, None) is None:
            raise SystemExit(
                f"Refusing to terminate Pod: output CSV failed validation: {path}"
            )

    if hasattr(os, "sync"):
        os.sync()


def requested_pod_action() -> str:
    action = os.environ.get("RUNPOD_POD_ACTION", "").casefold().strip()
    if not action:
        action = "delete" if os.environ.get("AUTO_TERMINATE_POD", "").casefold() in {
            "1",
            "true",
            "yes",
        } else "none"
    if action in {"off", "false", "no", "keep", "disabled"}:
        return "none"
    if action not in {"none", "stop", "delete"}:
        raise SystemExit(
            "RUNPOD_POD_ACTION must be one of: none, stop, delete"
        )
    return action


def finish_pod() -> None:
    action = requested_pod_action()
    if action == "none":
        print("RUNPOD_POD_ACTION=none; leaving Pod running.")
        return

    pod_id = os.environ.get("RUNPOD_POD_ID")
    api_key = os.environ.get("RUNPOD_API_KEY")
    if not pod_id or not api_key:
        print(
            "CSV is safe, but Pod was not changed because RUNPOD_POD_ID or "
            "RUNPOD_API_KEY is missing."
        )
        return

    method = "DELETE" if action == "delete" else "POST"
    url = f"https://rest.runpod.io/v1/pods/{pod_id}"
    if action == "stop":
        url += "/stop"
    request = urllib.request.Request(
        url,
        method=method,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8", errors="replace")
            print(f"RunPod {action} requested: HTTP {response.status} {body}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(
            f"CSV is safe, but Pod {action} failed: HTTP {exc.code} {body}"
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"CSV is safe, but Pod {action} failed: {exc}")


def main() -> None:
    validate_paths()
    args = sys.argv[1:]
    defaults = {
        "--data-dir": os.environ["RUNPOD_DATA_DIR"],
        "--model": os.environ["RUNPOD_MODEL"],
        "--model-cache": os.environ["RUNPOD_MODEL_CACHE"],
        "--batch-size": os.environ["RUNPOD_BATCH_SIZE"],
        "--max-new-tokens": os.environ["RUNPOD_MAX_NEW_TOKENS"],
        "--max-image-pixels": os.environ["RUNPOD_MAX_IMAGE_PIXELS"],
        "--attn-implementation": os.environ["RUNPOD_ATTN_IMPLEMENTATION"],
        "--output": os.environ["RUNPOD_OUTPUT"],
    }
    for option, value in defaults.items():
        if not option_is_set(args, option):
            args.extend([option, value])
    if env_bool("RUNPOD_LOCAL_FILES_ONLY") and "--local-files-only" not in args:
        args.append("--local-files-only")

    output = workspace_path(option_value(args, "--output", defaults["--output"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    script = workspace_path(
        os.environ.get("RUNPOD_MAIN_SCRIPT", "/workspace/code/main.py")
    )
    if not script.is_file():
        script = Path("/app/main.py")

    command = [sys.executable, str(script), *args]
    print("Running:", json.dumps(command), flush=True)
    subprocess.run(command, check=True)
    validate_output(output)
    print(f"Verified persistent output: {output}")
    finish_pod()


if __name__ == "__main__":
    main()
