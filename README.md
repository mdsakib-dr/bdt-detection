# 🇧🇩 Bangladeshi Taka Note Detection — Phase 2

**Deployment of YOLOv8 Detection Model via REST API & Docker**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)](https://ultralytics.com)
[![Docker](https://img.shields.io/badge/Docker-ready-blue)](https://docker.com)

---

## 📁 Project Structure

```
bdt-detection/
├── app/
│   ├── __init__.py          # Package marker
│   ├── main.py              # FastAPI application — all routes & request handling
│   └── inference.py         # YOLOv8 inference pipeline (model loader + predictor)
├── model/
│   └── best.pt              # ← Place your Phase-1 trained weights here
├── tests/
│   ├── test_api.py          # Automated API test suite (8 test cases)
│   └── test_images/         # ← Add 5+ real Taka note images here for testing
├── Task1_Inference_Pipeline.ipynb   # Task 1 — inference demo notebook
├── Dockerfile               # Docker image definition
├── .dockerignore            # Files excluded from Docker build
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## ⚙️ Prerequisites

| Tool | Minimum version | Install |
|---|---|---|
| Python | 3.11 | [python.org](https://python.org) |
| Docker | 24.x | [docs.docker.com](https://docs.docker.com/get-docker/) |
| Trained `best.pt` | Phase-1 output | See §1 below |

---

## 1️⃣ Get the Phase-1 Trained Weights

After running the Phase-1 notebook in Google Colab, download `best.pt`:

```python
# In your Phase-1 Colab notebook, add this cell at the end:
from google.colab import files
files.download('taka_detection/yolov8n_taka/weights/best.pt')
```

Then place `best.pt` inside the `model/` directory:

```
bdt-detection/model/best.pt
```

> **Without `best.pt` the API returns HTTP 500.** All other files are already included.

---

## 2️⃣ Running Locally (Without Docker)

### Install dependencies

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install CPU-only PyTorch first (saves ~3 GB vs full GPU build)
pip install torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Install the rest
pip install -r requirements.txt
```

### Start the API server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API is now available at **http://localhost:8000**

- Interactive docs (Swagger UI): http://localhost:8000/docs
- Alternative docs (ReDoc): http://localhost:8000/redoc
- Health check: http://localhost:8000/health

---

## 3️⃣ Dockerization

### Build the Docker image

```bash
docker build -t bdt-detection:latest .
```

Expected output (abbreviated):

```
[+] Building 180s (12/12) FINISHED
 => [base 1/5] FROM docker.io/library/python:3.11-slim
 => [base 2/5] RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 libgomp1
 => [base 3/5] COPY requirements.txt .
 => [base 4/5] RUN pip install torch torchvision && pip install -r requirements.txt
 => [base 5/5] COPY app/ model/
 => exporting to image
Successfully tagged bdt-detection:latest
```

### Run the Docker container

```bash
docker run -d \
  --name bdt-api \
  -p 8000:8000 \
  bdt-detection:latest
```

| Flag | Meaning |
|---|---|
| `-d` | Run in detached (background) mode |
| `--name bdt-api` | Give the container a friendly name |
| `-p 8000:8000` | Map host port 8000 → container port 8000 |

### Verify the container is running

```bash
docker ps
docker logs bdt-api
```

### Stop / remove the container

```bash
docker stop bdt-api
docker rm bdt-api
```

### Rebuild after code changes

```bash
docker build --no-cache -t bdt-detection:latest .
```

---

## 4️⃣ Using the API

### Endpoint: `POST /predict`

Accepts a JPEG or PNG image and returns detected Taka denominations.

#### curl

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/taka_note.jpg" \
  | python3 -m json.tool
```

#### curl with custom thresholds

```bash
curl -X POST "http://localhost:8000/predict?conf=0.4&iou=0.5" \
  -F "file=@/path/to/taka_note.jpg"
```

#### Python (requests)

```python
import requests

with open("taka_100.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": ("taka_100.jpg", f, "image/jpeg")},
    )

print(response.json())
```

#### Postman

1. Method: **POST**
2. URL: `http://localhost:8000/predict`
3. Body → **form-data** → key: `file` (type: File) → select image

### Sample JSON response

```json
{
  "status": "success",
  "filename": "taka_100.jpg",
  "detections": [
    {
      "class_name": "taka_100",
      "confidence": 0.8741,
      "bbox": [42.5, 18.3, 598.1, 461.7]
    }
  ],
  "total_detected": 1,
  "inference_time_ms": 87.34
}
```

### Response fields

| Field | Type | Description |
|---|---|---|
| `status` | string | `"success"` on OK, `"error"` on failure |
| `filename` | string | Original uploaded filename |
| `detections` | array | List of detected denominations |
| `detections[].class_name` | string | Denomination label, e.g. `taka_100` |
| `detections[].confidence` | float | Detection confidence (0–1) |
| `detections[].bbox` | array[4] | `[x_min, y_min, x_max, y_max]` in pixels |
| `total_detected` | int | Count of detections |
| `inference_time_ms` | float | Server-side inference latency |

### HTTP status codes

| Code | Meaning |
|---|---|
| 200 | Success |
| 400 | Bad request (wrong file type, empty file) |
| 413 | File too large (> 10 MB) |
| 500 | Server error (model not loaded, inference failure) |

---

## 5️⃣ Running the Tests

```bash
# Install test dependencies (if not already installed)
pip install httpx pillow pytest

# Run all 8 test cases against a running server
python tests/test_api.py --url http://localhost:8000

# Or via pytest
pytest tests/test_api.py -v
```

For real-image validation, add 5+ Taka banknote JPEG/PNG images to `tests/test_images/` before running.

---

## 6️⃣ Denomination Classes

The model detects the following classes (trained in Phase-1):

| Class label | Denomination |
|---|---|
| `taka_2` | ৳2 note |
| `taka_5` | ৳5 note |
| `taka_10` | ৳10 note |
| `taka_20` | ৳20 note |
| `taka_50` | ৳50 note |
| `taka_100` | ৳100 note |
| `taka_200` | ৳200 note |
| `taka_500` | ৳500 note |
| `taka_1000` | ৳1000 note |
| `coin_2t` | 2 Taka coin (bonus) |
| `coin_5t` | 5 Taka coin (bonus) |

---

## 7️⃣ Bonus — Cloud Deployment (Render)

### Deploy to Render (free tier)

1. Push this repository to GitHub
2. Go to [render.com](https://render.com) → **New → Web Service**
3. Connect your GitHub repo
4. Settings:
   - **Environment**: Docker
   - **Dockerfile path**: `./Dockerfile`
   - **Port**: `8000`
5. Click **Deploy**
6. Render provides a public URL like: `https://bdt-detection.onrender.com`

Test the public endpoint:

```bash
curl -X POST https://bdt-detection.onrender.com/predict \
  -F "file=@taka_100.jpg"
```

> **Note for Render free tier:** The service sleeps after 15 minutes of inactivity. First request after sleep takes ~30 seconds to warm up.

---

## 🧾 Task Submission Checklist

| Task | Marks | Deliverable | Status |
|---|---|---|---|
| 1. Inference pipeline | 15 | `Task1_Inference_Pipeline.ipynb` + `app/inference.py` | ✅ |
| 2. REST API | 25 | `app/main.py` | ✅ |
| 3. API testing | 10 | `tests/test_api.py` + screenshots | ✅ |
| 4. Dockerization | 30 | `Dockerfile` + `requirements.txt` | ✅ |
| 5. Documentation | 20 | `README.md` + folder structure | ✅ |
| Bonus: Cloud | +15 | Render/Railway public URL | Optional |

---

## 📝 Notes

- `YOLOv26` referenced in the assignment does not exist; the project correctly uses **YOLOv8** (Ultralytics), which is what Phase-1 trained.
- The `opencv-python-headless` package is used (not `opencv-python`) to avoid GUI dependencies and keep the Docker image lean.
- CPU-only PyTorch is installed by default. For GPU inference, remove `--index-url https://download.pytorch.org/whl/cpu` from the `Dockerfile` and `requirements.txt`.
