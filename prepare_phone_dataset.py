"""
Build a unified, leakage-free 1-class ('phone') YOLO dataset combining:
  1. Cleaned 'laptop and phone detection.v1i.yolov8' (front-facing webcam domain,
     split by contiguous frame_N blocks to prevent adjacent-frame leakage, filtering
     oversized window mislabels and unlabeled-phone negative frames).
  2. 'datasets_prepared/exam_cheating_detection' (classroom exam 'phone' boxes +
     clean exam hard negatives such as pens, papers, desks, and normal students).
"""
from __future__ import annotations

import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
import yaml
from ultralytics import YOLO


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def prepare_phone_dataset(dst_dir: str = "datasets_prepared/phone_detector") -> Path:
    dst = Path(dst_dir)
    if dst.exists():
        shutil.rmtree(dst)
    for sp in ("train", "valid", "test"):
        (dst / sp / "images").mkdir(parents=True, exist_ok=True)
        (dst / sp / "labels").mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Counter] = {sp: Counter() for sp in ("train", "valid", "test")}

    # --- 1. Webcam dataset: laptop and phone detection.v1i.yolov8 ---
    lp_root = Path("laptop and phone detection.v1i.yolov8/train")
    lp_imgs = sorted((lp_root / "images").glob("*.*"))

    # Batch-check non-phone frames with COCO yolo11s.pt to exclude unlabeled phones
    coco = YOLO("yolo11s.pt")
    neg_candidates: List[Tuple[Path, Path]] = []
    pos_candidates: List[Tuple[Path, Path, List[str]]] = []

    for ip in lp_imgs:
        if ip.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        lp = lp_root / "labels" / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        raw_lines = [l.strip().split() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
        phone_lines: List[str] = []
        corrupted = False
        for parts in raw_lines:
            if parts[0] != "0":
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            ar = bw * bh
            if ar > 0.35:
                corrupted = True
                break
            aspect = max(bw / max(1e-6, bh), bh / max(1e-6, bw))
            if ar >= 0.002 and aspect <= 6.0:
                phone_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if corrupted:
            stats["train"]["skipped_corrupted"] += 1
            continue
        if phone_lines:
            pos_candidates.append((ip, lp, phone_lines))
        else:
            neg_candidates.append((ip, lp))

    dirty_neg_paths = set()
    neg_paths_only = [p[0] for p in neg_candidates]
    for i in range(0, len(neg_paths_only), 16):
        chunk = neg_paths_only[i : i + 16]
        results = coco(chunk, conf=0.45, classes=[67], device=0, half=True, verbose=False)
        for ip, res in zip(chunk, results):
            if res.boxes is not None and len(res.boxes) > 0:
                dirty_neg_paths.add(ip)

    def _lp_split(fname: str) -> str:
        m = re.search(r"frame_(\d+)", fname)
        fnum = int(m.group(1)) if m else 0
        if fnum < 5160:
            return "train"
        if fnum < 6070:
            return "valid"
        return "test"

    for ip, _, plines in pos_candidates:
        sp = _lp_split(ip.name)
        _link_or_copy(ip, dst / sp / "images" / f"webcam_{ip.name}")
        (dst / sp / "labels" / f"webcam_{ip.stem}.txt").write_text("\n".join(plines) + "\n", encoding="utf-8")
        stats[sp]["webcam_pos"] += 1

    # Keep full valid/test negatives for honest evaluation, but randomly subsample train negatives
    # (~130 webcam + ~130 exam = 260 neg vs 491 pos) so positive phone gradients dominate cleanly.
    rng = random.Random(42)
    train_webcam_negs = [
        ip for ip, _ in neg_candidates
        if ip not in dirty_neg_paths and _lp_split(ip.name) == "train"
    ]
    kept_train_webcam_negs = set(rng.sample(train_webcam_negs, min(130, len(train_webcam_negs))))

    for ip, _ in neg_candidates:
        if ip in dirty_neg_paths:
            stats["train"]["skipped_unlabeled_neg"] += 1
            continue
        sp = _lp_split(ip.name)
        if sp == "train" and ip not in kept_train_webcam_negs:
            continue
        _link_or_copy(ip, dst / sp / "images" / f"webcam_{ip.name}")
        (dst / sp / "labels" / f"webcam_{ip.stem}.txt").write_text("", encoding="utf-8")
        stats[sp]["webcam_neg"] += 1

    # --- 2. Classroom exam dataset: datasets_prepared/exam_cheating_detection ---
    ex_root = Path("datasets_prepared/exam_cheating_detection")
    ex_train_neg_pool: List[Path] = []
    for ip in sorted((ex_root / "train" / "images").glob("*.*")):
        if ip.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        lp = ex_root / "train" / "labels" / f"{ip.stem}.txt"
        if lp.exists():
            cids = {int(l.split()[0]) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()}
            if 5 not in cids and 9 not in cids:
                ex_train_neg_pool.append(ip)
    kept_train_exam_negs = set(rng.sample(ex_train_neg_pool, min(130, len(ex_train_neg_pool))))

    for sp in ("train", "valid", "test"):
        img_dir = ex_root / sp / "images"
        lbl_dir = ex_root / sp / "labels"
        if not img_dir.exists():
            continue
        for ip in sorted(img_dir.glob("*.*")):
            if ip.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            lp = lbl_dir / f"{ip.stem}.txt"
            if not lp.exists():
                continue
            raw_lines = [l.strip().split() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
            cids = {int(p[0]) for p in raw_lines}
            if 9 in cids and 5 not in cids:
                stats[sp]["skipped_using_phone_no_box"] += 1
                continue
            out_lines = [
                f"0 {p[1]} {p[2]} {p[3]} {p[4]}"
                for p in raw_lines if int(p[0]) == 5
            ]
            if not out_lines and sp == "train" and ip not in kept_train_exam_negs:
                continue
            _link_or_copy(ip, dst / sp / "images" / f"exam_{ip.name}")
            content = ("\n".join(out_lines) + "\n") if out_lines else ""
            (dst / sp / "labels" / f"exam_{ip.stem}.txt").write_text(content, encoding="utf-8")
            stats[sp]["exam_pos" if out_lines else "exam_neg"] += 1

    cfg = {
        "path": str(dst.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["phone"],
    }
    yaml_path = dst / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print("=" * 65)
    print(f"Prepared 1-class phone dataset -> {yaml_path}")
    for sp in ("train", "valid", "test"):
        print(f"  {sp:<6}: {dict(stats[sp])}")
    print("=" * 65)
    return yaml_path


if __name__ == "__main__":
    prepare_phone_dataset()
