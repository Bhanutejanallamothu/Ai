from __future__ import annotations

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from pathlib import Path
from PIL import Image
import io
import json
from typing import Dict, Any

from .part_knowledge import PART_PURPOSE

app = FastAPI(title="Parts Identification API", version="1.0")

# =====================================================
# CONFIG – update paths if needed
# =====================================================
CAR_YOLO_PATH = "runs/classify/train/weights/best.pt"
BIKE_YOLO_PATH = "runs/classify/train2/weights/best.pt"

CAR_CLIP_INDEX_DIR = "models/car_clip"
BIKE_CLIP_INDEX_DIR = "models/bike_clip"

DEVICE = "cpu"

# =====================================================
# LOADERS
# =====================================================
def load_yolo(model_path: str):
    try:
        from ultralytics import YOLO
        p = Path(model_path)
        if p.exists():
            print(f"[OK] Loading YOLO model: {p}")
            return YOLO(str(p))
    except Exception as e:
        print(f"[WARN] YOLO load failed: {e}")
    return None


def load_clip(index_dir: str):
    try:
        import faiss
        import open_clip
        import torch

        idx_dir = Path(index_dir)
        index_path = idx_dir / "index.faiss"
        labels_path = idx_dir / "labels.json"

        if not index_path.exists() or not labels_path.exists():
            return None

        index = faiss.read_index(str(index_path))
        labels = json.loads(labels_path.read_text(encoding="utf-8"))

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model = model.to(DEVICE).eval()

        print(f"[OK] Loaded CLIP index: {idx_dir}")
        return (model, preprocess, index, labels)

    except Exception as e:
        print(f"[WARN] CLIP load failed: {e}")
        return None


# =====================================================
# BACKENDS (loaded once at import)
# =====================================================
BACKENDS = {
    "car": {
        "yolo": load_yolo(CAR_YOLO_PATH),
        "clip": load_clip(CAR_CLIP_INDEX_DIR),
    },
    "bike": {
        "yolo": load_yolo(BIKE_YOLO_PATH),
        "clip": load_clip(BIKE_CLIP_INDEX_DIR),
    },
}

# =====================================================
# HELPERS
# =====================================================
def load_image(upload: UploadFile) -> Image.Image:
    data = upload.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload")
    return Image.open(io.BytesIO(data)).convert("RGB")


def infer_yolo(model, image: Image.Image, topk: int) -> Dict[str, Any]:
    res = model.predict(image)
    probs = res[0].probs
    names = res[0].names

    scores = probs.data.cpu().numpy()
    idxs = scores.argsort()[-topk:][::-1]

    best_idx = int(probs.top1)
    return {
        "method": "yolo",
        "part": names[best_idx],
        "confidence": float(probs.top1conf),
        "alternatives": [
            {"part": names[int(i)], "confidence": float(scores[int(i)])}
            for i in idxs
        ],
    }


def infer_clip(clip_backend, image: Image.Image, topk: int) -> Dict[str, Any]:
    import torch
    import numpy as np

    model, preprocess, index, labels = clip_backend

    with torch.no_grad():
        x = preprocess(image).unsqueeze(0).to(DEVICE)
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        q = feat.cpu().numpy().astype("float32")

    scores, idxs = index.search(q, topk)

    results = []
    for s, i in zip(scores[0], idxs[0]):
        meta = labels[int(i)]
        results.append({
            "part": meta["label"],
            "confidence": float(s),
            "ref_file": meta.get("file"),
        })

    return {
        "method": "clip",
        "part": results[0]["part"],
        "confidence": results[0]["confidence"],
        "alternatives": results,
    }

# =====================================================
# API
# =====================================================
@app.post("/identify-part")
def identify_part(
    vehicle_type: str = Query(..., description="car or bike"),
    image: UploadFile = File(...),
    prefer: str = Query("auto", description="auto | yolo | clip"),
    topk: int = Query(5, ge=1, le=10),
):
    vehicle_type = vehicle_type.lower().strip()
    if vehicle_type not in BACKENDS:
        raise HTTPException(status_code=400, detail="vehicle_type must be 'car' or 'bike'")

    backend = BACKENDS[vehicle_type]
    img = load_image(image)

    result = None

    if prefer == "yolo":
        if backend["yolo"] is None:
            raise HTTPException(status_code=400, detail="YOLO model not available")
        result = infer_yolo(backend["yolo"], img, topk)

    elif prefer == "clip":
        if backend["clip"] is None:
            raise HTTPException(status_code=400, detail="CLIP index not available")
        result = infer_clip(backend["clip"], img, topk)

    else:  # auto
        if backend["yolo"] is not None:
            result = infer_yolo(backend["yolo"], img, topk)
        elif backend["clip"] is not None:
            result = infer_clip(backend["clip"], img, topk)
        else:
            raise HTTPException(status_code=500, detail="No inference backend available")

    part = result["part"]
    purpose = PART_PURPOSE.get(part) or PART_PURPOSE.get(part.lower()) or "Purpose not available."

    return {
        "vehicle_type": vehicle_type,
        "part": part,
        "confidence": result["confidence"],
        "purpose": purpose,
        "method": result["method"],
        "alternatives": result["alternatives"],
    }
