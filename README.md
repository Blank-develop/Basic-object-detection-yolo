# Real-time Object Detection — YOLOv8

A web application that runs YOLOv8 object detection on uploaded images via a FastAPI backend and a browser-based frontend.

## How it works

1. Upload an image through the browser UI
2. The image is sent to the FastAPI backend (`POST /detect`)
3. YOLOv8 nano model runs inference and draws bounding boxes
4. The annotated image and detection list are returned to the browser

## Project structure

```
.
├── main.py            # FastAPI backend
├── index.html         # Frontend UI
├── requirements.txt   # Python dependencies
└── yolov8n.pt         # YOLOv8 nano weights (auto-downloaded on first run)
```

## Requirements

- Python 3.10+
- pip

## Setup

**1. Create and activate a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

> On first run, the YOLOv8 nano weights (`yolov8n.pt`) will be downloaded automatically (~6 MB).

## Running the app

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### Option A — use the built-in server (recommended)

Open `http://127.0.0.1:8000` in your browser. The backend serves `index.html` directly, so there are no CORS issues.

### Option B — use VS Code Live Server

If you open `index.html` with VS Code's Live Server extension (port 5500), the frontend is already configured to call the API at `http://127.0.0.1:8000`. Just make sure uvicorn is running in parallel.

## API

### `POST /detect`

Upload an image and receive detection results.

**Request:** `multipart/form-data` with field `file` (image)

**Response:**
```json
{
  "detections": [
    {
      "label": "person",
      "confidence": 0.92,
      "bbox": [x1, y1, x2, y2]
    }
  ],
  "count": 1,
  "annotated_image": "data:image/jpeg;base64,..."
}
```

**Errors:**
| Status | Reason |
|--------|--------|
| 400 | File is not an image |
| 400 | Image could not be decoded |

## Configuration

| Setting | Location | Default |
|---------|----------|---------|
| Confidence threshold | `main.py` line 43 | `0.4` |
| YOLO model size | `main.py` line 20 | `yolov8n` (nano) |

To use a larger/more accurate model, change `yolov8n.pt` to `yolov8s.pt`, `yolov8m.pt`, etc.

## Troubleshooting

**`ModuleNotFoundError`** — make sure your virtual environment is activated before running uvicorn.

**`405 Method Not Allowed`** — you are likely opening `index.html` as a file (`file://`). Use `http://127.0.0.1:8000` or VS Code Live Server instead.

**Model loading error on Python 3.14+** — requires `ultralytics>=8.3.0` and a recent PyTorch build. The pinned versions in `requirements.txt` are compatible.
