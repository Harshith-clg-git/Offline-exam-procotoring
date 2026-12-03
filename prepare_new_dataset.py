"""
Pre-resize high-resolution (12MP-48MP) images in 'Exam Cheating Detection.v1i.yolov8'
to max side 1024px (preserving exact aspect ratio so YOLO normalized labels stay identical)
into 'datasets_prepared/exam_cheating_detection/' for ultra-fast RTX 3060 GPU training.
"""
from __future__ import annotations

import shutil
from pathlib import Path
import cv2
import yaml


def prepare(
    src_dir: str = "Exam Cheating Detection.v1i.yolov8",
    dst_dir: str = "datasets_prepared/exam_cheating_detection",
    max_side: int = 1024,
) -> Path:
    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source dataset not found: {src}")

    print(f"Preparing {src} -> {dst} (max_side={max_side}px)...")
    dst.mkdir(parents=True, exist_ok=True)

    for split in ["train", "valid", "test"]:
        s_img_dir = src / split / "images"
        s_lbl_dir = src / split / "labels"
        if not s_img_dir.exists():
            continue

        d_img_dir = dst / split / "images"
        d_lbl_dir = dst / split / "labels"
        d_img_dir.mkdir(parents=True, exist_ok=True)
        d_lbl_dir.mkdir(parents=True, exist_ok=True)

        imgs = list(s_img_dir.glob("*.*"))
        resized_cnt = 0
        copied_cnt = 0
        for idx, img_p in enumerate(imgs, 1):
            if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue

            out_img = d_img_dir / img_p.name
            out_lbl = d_lbl_dir / f"{img_p.stem}.txt"
            src_lbl = s_lbl_dir / f"{img_p.stem}.txt"

            if not out_img.exists():
                im = cv2.imread(str(img_p))
                if im is None:
                    continue
                h, w = im.shape[:2]
                if max(h, w) > max_side:
                    scale = max_side / float(max(h, w))
                    new_w, new_h = int(round(w * scale)), int(round(h * scale))
                    im = cv2.resize(im, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(out_img), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    resized_cnt += 1
                else:
                    shutil.copyfile(img_p, out_img)
                    copied_cnt += 1

            if src_lbl.exists() and not out_lbl.exists():
                shutil.copyfile(src_lbl, out_lbl)

            if idx % 200 == 0:
                print(f"  [{split}] {idx}/{len(imgs)} images processed...")

        print(f"  [{split}] Done: {len(imgs)} total (resized={resized_cnt}, copied={copied_cnt})")

    src_yaml = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    out_yaml = dst / "data.yaml"
    cfg = {
        "path": str(dst.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": src_yaml["nc"],
        "names": src_yaml["names"],
    }
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"Prepared dataset config saved to: {out_yaml}")
    return out_yaml


if __name__ == "__main__":
    prepare()
