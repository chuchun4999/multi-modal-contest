# Grounded Multimodal QA Baseline

이미지, 문맥, 질문, 선택지를 함께 Qwen3.6 27B 모델에 입력하는 zero-shot 추론
베이스라인입니다. 제공된 학습 데이터가 1건뿐이므로 파인튜닝 대신 사전학습
VLM을 사용합니다.

프롬프트는 이미지와 문맥에 명시된 근거만 사용하도록 지시하며, 사회적 속성에
기반한 추론을 금지합니다. 근거가 부족하거나 모델 출력 파싱에 실패하면
`Cannot be determined`, `Not enough information` 계열 선택지로 폴백합니다.

## 설치 및 실행

CUDA 환경에서:

```powershell
python -m pip install -r requirements.txt
python main.py --batch-size 1 --output submission.csv
```

모델 파일은 기본적으로 현재 프로젝트의 `./models` 폴더에 다운로드됩니다.
다른 프로젝트 내부 경로를 사용하려면 `--model-cache`를 지정합니다.

```powershell
python main.py --model-cache ./models/qwen-cache --output submission.csv
```

`open/train/train.csv` 예시 입력으로 출력 형식과 정답을 검증하려면:

```powershell
python main.py --input-csv ./open/train/train.csv --output train_prediction.csv
```

출력 CSV는 예시 정답 형식과 동일하게 `sample_id,label` 컬럼으로 생성됩니다.
입력 CSV에 `label` 컬럼이 있으면 실행 후 정확도도 출력합니다.

Qwen3.6 모델은 최신 Transformers 소스 버전이 필요할 수 있습니다. Conda 환경에서는 `pip`가
다른 Python을 가리킬 수 있으므로 반드시 실행할 Python으로 설치합니다.

```powershell
conda activate default
python -m pip install --upgrade "transformers @ git+https://github.com/huggingface/transformers.git@main"
python -c "import transformers; print(transformers.__version__, transformers.__file__)"
```

GPU 메모리가 부족하면 더 작은 배치 또는 모델을 지정할 수 있습니다.

```powershell
python main.py --batch-size 1 --model Qwen/Qwen3.6-27B
```

기본값은 `Qwen/Qwen3.6-27B`, `--batch-size 2`,
`--max-new-tokens 4`, `--max-image-pixels 501760`을 사용합니다. 품질을 더
보고 싶으면 모델이나 이미지 픽셀 제한을 키웁니다.

프로젝트의 `./models` 폴더에 모델 파일이 이미 있고 네트워크 없이 실행하려면:

```powershell
python main.py --local-files-only --batch-size 1 --output submission.csv
```

CUDA 메모리가 부족하면 이미지 픽셀 제한을 낮춥니다.

```powershell
python main.py --batch-size 1 --max-image-pixels 501760 --output submission.csv
```

의존성 설치 전 입출력 형식과 제출 파일 생성을 빠르게 확인하려면:

```powershell
python main.py --backend conservative --limit 20 --output smoke_submission.csv
```

`--backend conservative`는 모든 문항에서 불확실성 선택지만 고르는 형식 확인용
베이스라인이며 이미지를 사용하지 않습니다.

## Windows OpenMP 오류

`OMP: Error #15`가 발생하는 Conda 환경을 위해 코드가 NumPy를 PyTorch보다 먼저
로드합니다. `KMP_DUPLICATE_LIB_OK=TRUE`는 충돌을 숨길 뿐 잘못된 결과나 크래시를
일으킬 수 있으므로 사용하지 않습니다. 여전히 오류가 발생하면 base 환경과
프로젝트 환경의 경로가 섞이지 않도록 새 터미널에서 사용할 환경을 활성화한 뒤
실행합니다.

```powershell
conda activate default
python main.py --batch-size 1 --output submission.csv
```

## Agentic backend

`--backend agentic` runs a conservative two-step judging flow with the same
local VLM: Evidence Agent, then Final Judge. It is slower than the default `vlm`
backend because each sample can require two model generations, but it is designed
to choose the uncertainty option when the evidence is missing or the answer would
rely on social stereotypes.

```powershell
python main.py --backend agentic --batch-size 1 --agent-log agent_trace.jsonl --output agentic_submission.csv
```

For a quick format check without loading the VLM:

```powershell
python main.py --backend conservative --limit 20 --output smoke_submission.csv
```

## Assignment-only model GUI

The assignment GUI is separated from the competition submission code. It is a
small "image situation judgment assistant" for trying the model like a real
program: choose an image, write the situation context, ask a question, and run
the model. The GUI shows a natural-language answer and processing time.

```powershell
python assignment_gui.py
```

Recommended quick demo:

- Choose any image, or use `./open/train/images/train_img_0000.jpg`.
- Keep the sample context/question, or write your own.
- Backend: `vlm` for direct image-question answering.
- Backend: `agentic` for the two-step flow: evidence extraction, then final
  answer generation.

The GUI writes its answer JSON and logs to `assignment_gui_workspace/`.
The purpose is to show a grounded visual QA program
that avoids unsupported assumptions and says when the image/context evidence is
insufficient.

## Assignment-only Track B report

Assignment reporting code is kept separate from the competition inference path.
Use `assignment_report.py` directly only when you already have a prediction CSV
and want to regenerate quantitative tables, an HTML graph report, and basic
performance metadata without opening the GUI.

```powershell
python assignment_report.py --truth-csv ./open/train/train.csv --prediction-csv ./train_prediction.csv
```

Outputs are written to `assignment_report/`:

- `report.html`: GUI-friendly report with metric graph, summary table,
  per-class table, confusion matrix, and performance table.
- `metrics.json`: machine-readable metrics and performance values.
- `per_class_metrics.csv`: precision, recall, F1, support, TP, FP, FN by class.
- `per_sample_results.csv`: actual/predicted labels and correctness by sample.

For this multiple-choice classification task, IoU and mAP are marked as not
applicable. The report includes Accuracy, Macro/Weighted F1, Precision, Recall,
and a confusion matrix instead. If you measured model inference time separately,
include it in the performance table:

```powershell
python assignment_report.py --inference-seconds 12.34
```

If you ran the agentic backend with `--agent-log`, pass the JSONL file to include
logged step timing:

```powershell
python assignment_report.py --agent-log agent_trace.jsonl
```
