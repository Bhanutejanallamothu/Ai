from __future__ import annotations
from pathlib import Path
import random
import re
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def normalize_label(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", "_", s)          # spaces -> _
    s = re.sub(r"[^a-z0-9_]+", "", s)   # safe chars only
    return s

def extract_label_from_filename(filename: str) -> str:
    """
    Your case: label is the filename itself (without extension).
    Example: 'ABS Unit & Sensors.jpg' -> 'ABS Unit & Sensors'
    """
    return Path(filename).stem.strip()

def build_yolo_cls_dataset_from_folder(
    src_images_dir: str,
    out_dataset_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
    copy: bool = True,
):
    random.seed(seed)
    src_dir = Path(src_images_dir)
    out_root = Path(out_dataset_dir)
    train_root = out_root / "train"
    val_root = out_root / "val"

    if not src_dir.exists():
        raise FileNotFoundError(f"Source folder not found: {src_dir}")

    imgs = [p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not imgs:
        raise FileNotFoundError(f"No images found in: {src_dir}")

    # group by label
    by_label: dict[str, list[Path]] = {}
    for img in imgs:
        raw = extract_label_from_filename(img.name)
        label = normalize_label(raw)
        by_label.setdefault(label, []).append(img)

    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)

    mover = shutil.copy2 if copy else shutil.move

    total_train = total_val = 0
    print(f"Found {len(imgs)} images in {src_dir}")
    print(f"Inferred {len(by_label)} classes")

    for label, images in sorted(by_label.items(), key=lambda x: len(x[1]), reverse=True):
        random.shuffle(images)
        n = len(images)

        # ✅ robust split: ensure val gets at least 1 when possible
        if n == 1:
            train_imgs, val_imgs = images, []
        else:
            val_count = max(1, int(round(n * (1 - train_ratio))))
            val_count = min(val_count, n - 1)  # keep at least 1 train
            train_count = n - val_count

            train_imgs = images[:train_count]
            val_imgs = images[train_count:]

        (train_root / label).mkdir(exist_ok=True)
        (val_root / label).mkdir(exist_ok=True)

        for img in train_imgs:
            mover(img, train_root / label / img.name)
        for img in val_imgs:
            mover(img, val_root / label / img.name)

        total_train += len(train_imgs)
        total_val += len(val_imgs)
        print(f"{label}: {len(train_imgs)} train, {len(val_imgs)} val")

    print(f"\n✅ Dataset created at: {out_root}")
    print(f"Train images: {total_train} | Val images: {total_val}")

    if total_val == 0:
        print("\n⚠️ Validation is empty (likely 1 image per class).")
        print("   Training a classifier will overfit. Consider CLIP similarity search (recommended MVP).")

if __name__ == "__main__":
    # CHANGE THESE for Bikes/Cars builds
    build_yolo_cls_dataset_from_folder(
        src_images_dir="Cars",   # <-- your raw folder
        out_dataset_dir="Car_output",    # <-- output dataset
        train_ratio=0.8,
        seed=42,
        copy=True
    )
