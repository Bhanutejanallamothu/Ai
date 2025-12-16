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

def extract_label_from_filename(filename: str) -> str | None:
    stem = Path(filename).stem.strip()

    # 1) label__anything
    if "__" in stem:
        return stem.split("__", 1)[0].strip()

    # 2) label-anything (only if you truly use dash as delimiter)
    if "-" in stem:
        return stem.split("-", 1)[0].strip()

    # 3) label (anything)
    m = re.match(r"^(.*?)\s*\(.*\)$", stem)
    if m:
        return m.group(1).strip()

    # 4) label_001 or label 001
    m = re.match(r"^(.*?)[_ ]\d+$", stem)
    if m:
        return m.group(1).strip()

    # ✅ 5) FALLBACK: filename itself is the label (your case)
    # Example: "Alloy Wheels.jpg" -> "Alloy Wheels"
    return stem


def build_yolo_cls_dataset_from_folder(
    src_images_dir: str,
    out_dataset_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
    copy: bool = True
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

    by_label: dict[str, list[Path]] = {}
    skipped: list[str] = []

    for img in imgs:
        raw = extract_label_from_filename(img.name)
        if raw is None:
            skipped.append(img.name)
            continue
        label = normalize_label(raw)
        by_label.setdefault(label, []).append(img)

    if not by_label:
        raise ValueError(
            "Could not extract any labels from filenames.\n"
            "Please share 3 example filenames and I’ll adapt the parser."
        )

    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)

    mover = shutil.copy2 if copy else shutil.move

    total_train = total_val = 0
    print(f"Found {len(imgs)} images in {src_dir}")
    print(f"Inferred {len(by_label)} classes")

    if skipped:
        print(f"Skipped {len(skipped)} images (label not parsed). First 10: {skipped[:10]}")

    for label, images in sorted(by_label.items(), key=lambda x: len(x[1]), reverse=True):
        random.shuffle(images)

        if len(images) == 1:
            train_imgs, val_imgs = images, []
        else:
            split_idx = max(1, int(len(images) * train_ratio))
            train_imgs = images[:split_idx]
            val_imgs = images[split_idx:]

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
    print("Now train with: model.train(data='<out_dataset_dir>', task='classify')")

if __name__ == "__main__":
    # CHANGE THESE:
    build_yolo_cls_dataset_from_folder(
        src_images_dir="Bikes",  # your existing single-folder images
        out_dataset_dir="Bike_output",         # output folder YOLO expects
        train_ratio=0.8,
        seed=42,
        copy=True
    )
