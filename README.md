# mri-ai-api

REST API (FastAPI) that serves a CNN classifying brain MRI slices as
Alzheimer's disease (AD) or healthy control (HC).

> ⚠️ Educational project, not a clinical tool. Test accuracy ~75%.

## Requirements

- Python 3.11 (TensorFlow does not support Python 3.14 yet)
- [Git LFS](https://git-lfs.com/) (the trained model is stored with LFS)

## Setup

```powershell
git lfs install
git clone https://github.com/RafaelUriostegui/mri-ai-api.git
cd mri-ai-api
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python -m uvicorn app.main:app --reload
```

Interactive docs at `http://127.0.0.1:8000/docs`.

## Run with Docker

```powershell
docker build -t mri-ai-api .
docker run -p 8000:8000 mri-ai-api
```

## Tests

```powershell
python -m pytest
```

Covers `/health`, a regression check on a known MRI sample, and the three
invalid-input cases (empty file, non-image, color image).

## Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/health` | Service status check |
| POST | `/predict` | Upload an MRI image, get the predicted class and probabilities |

Example response from `/health`:

```json
{"status": "ok"}
```

Example response from `/predict`:

```json
{
  "label": "HC",
  "probabilities": {
    "HC": 0.7461723685264587,
    "AD": 0.2538275718688965
  }
}
```

`/predict` returns `400 Bad Request` when the file is empty, is not an image,
or is not grayscale. The `detail` field explains the problem.

## Notes

- Images are converted to 128×128 grayscale and normalized to [-1, 1] before inference, matching the training pipeline.
- Data: [Falah/Alzheimer_MRI](https://huggingface.co/datasets/Falah/Alzheimer_MRI) (Hugging Face).
- Model trained in a course lab (AI for Diagnosis of Neurodegenerative Diseases, Tecnológico de Monterrey).

## Limitations

- **Not a clinical tool.** The model reaches 75.3% accuracy on the test set
  (ROC-AUC 0.83). This is an educational project and must not be used for diagnosis.
- **Input validation checks format, not content.** The API rejects empty files,
  non-image files, and color images. However, any grayscale image (e.g., a chest
  X-ray or a black-and-white photo) passes validation.
- **The model always returns a prediction.** Softmax distributes 100% of the
  probability between HC and AD, so the model cannot say "this is not a brain MRI."
  Out-of-distribution inputs may receive confident but meaningless predictions.

## Possible improvements

- Docker image
- Public demo
- Out-of-distribution detection (reject non-MRI grayscale images)