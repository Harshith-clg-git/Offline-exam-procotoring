"""
Merge multiple Roboflow / YOLO exam-proctoring datasets into a unified,
leakage-free dataset for training a much stronger detector.

Usage:
    1. Place downloaded Roboflow ZIP files or extracted dataset folders inside:
         datasets_raw/
       (It will also automatically include 'Exam Proctoring.v1i.yolov8' if present.)
    2. Run:
         python merge_datasets.py
    3. Train on the merged dataset:
         python train.py --data datasets_merged/data.yaml --model yolov8s.pt --epochs 60
"""
from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import yaml


# Unified target classes:
#   0: cheating       (suspicious head turns, peeking, paper passing, cheat slips, notes)
#   1: non-cheating   (normal exam-taking posture / writing)
#   2: phone          (mobile phone / smartwatch / prohibited device visible)
UNIFIED_CLASSES = {
    0: "cheating",
    1: "non-cheating",
    2: "phone",
}

# Mapping from diverse Roboflow/public dataset class names -> unified class ID
CLASS_SYNONYMS: Dict[str, int] = {
    # Cheating behaviors / slips
    "cheating": 0,
    "cheat": 0,
    "cheater": 0,
    "looking_around": 0,
    "looking-around": 0,
    "looking_away": 0,
    "looking": 0,
    "peeking": 0,
    "head_turn": 0,
    "paper_passing": 0,
    "paper-passing": 0,
    "passing_paper": 0,
    "exchanging": 0,
    "cheat_slip": 0,
    "cheat slip": 0,
    "cheat_sheet": 0,
    "cheatsheet": 0,
    "notes": 0,
    "book": 0,
    "suspicious": 0,
    "malpractice": 0,
    "copying": 0,
    "turning": 0,
    "bend": 0,
    "memberi contekan": 0,
    "menengok": 0,
    "menunduk": 0,
    # Normal behaviors
    "non-cheating": 1,
    "non_cheating": 1,
    "noncheating": 1,
    "not_cheating": 1,
    "not-cheating": 1,
    "no cheating": 1,
    "no-cheating": 1,
    "normal": 1,
    "normal movement": 1,
    "normal_movement": 1,
    "normal sitting": 1,
    "good": 1,
    "writing": 1,
    "student": 1,
    "person": 1,
    "sitting": 1,
    "answer sheet": 1,
    "answer_sheet": 1,
    # Prohibited electronics
    "phone": 2,
    "phone use": 2,
    "using phone": 2,
    "handphone": 2,
    "cell phone": 2,
    "cell_phone": 2,
    "cellphone": 2,
    "mobile": 2,
    "mobile phone": 2,
    "mobile_phone": 2,
    "smartphone": 2,
    "phone-looking": 2,
    "phone_usage": 2,
    "watch": 2,
    "smartwatch": 2,
    "earphone": 2,
    "earphones": 2,
    "earbuds": 2,
    "headphones": 2,
    "tablet": 2,
    "gadget": 2,
}


def map_class_name(raw_name: str) -> int | None:
    key = raw_name.strip().lower().replace('"', "").replace("'", "")
    if key in CLASS_SYNONYMS:
        return CLASS_SYNONYMS[key]
    if "non" in key and "cheat" in key:
        return 1
    if "not" in key and "cheat" in key:
        return 1
    if "cheat" in key or "peek" in key or "pass" in key or "slip" in key:
        return 0
    if "phone" in key or "mobile" in key or "watch" in key or "ear" in key:
        return 2
    if "normal" in key or "good" in key or "writ" in key:
        return 1
    return None


def extract_zips(raw_dir: Path) -> None:
    for zp in raw_dir.glob("*.zip"):
        target = raw_dir / zp.stem
        if not target.exists():
            print(f"Extracting {zp.name} -> {target} ...")
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(target)


def find_dataset_roots(search_dirs: List[Path]) -> List[Path]:
    roots: List[Path] = []
    seen = set()
    for base in search_dirs:
        if not base.exists():
            continue
        for yaml_file in base.rglob("data.yaml"):
            parent = yaml_file.parent.resolve()
            if parent not in seen:
                seen.add(parent)
                roots.append(parent)
    return roots


def extract_video_group(filename: str) -> str:
    """Group sequential video frames together so train/val splits don't leak."""
    stem = Path(filename).stem
    if "_mp4-" in stem:
        return stem.split("_mp4-")[0]
    if ".rf." in stem:
        prefix = stem.split(".rf.")[0]
        # Strip trailing frame counters if present
        parts = prefix.rsplit("-", 1)
        return parts[0] if len(parts) > 1 and parts[1].isdigit() else prefix
    return stem


def collect_samples(ds_root: Path) -> Tuple[List[dict], Counter]:
    data_yaml = ds_root / "data.yaml"
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_names = cfg.get("names", [])
    if isinstance(raw_names, list):
        id_to_name = {i: n for i, n in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        id_to_name = {int(k): v for k, v in raw_names.items()}
    else:
        return [], Counter()

    id_remap: Dict[int, int] = {}
    for cid, cname in id_to_name.items():
        mapped = map_class_name(str(cname))
        if mapped is not None:
            id_remap[cid] = mapped

    if not id_remap:
        print(f"  [Skip] No recognized classes in {ds_root}: {id_to_name}")
        return [], Counter()

    samples = []
    stats = Counter()
    seen_hashes = set()

    for split in ["train", "valid", "val", "test"]:
        img_dir = ds_root / split / "images"
        lbl_dir = ds_root / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue

        for img_path in img_dir.glob("*.*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            new_lines = []
            has_cheating_or_phone = False
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                old_cid = int(float(parts[0]))
                if old_cid not in id_remap:
                    continue
                new_cid = id_remap[old_cid]
                new_lines.append(f"{new_cid} " + " ".join(parts[1:5]))
                stats[UNIFIED_CLASSES[new_cid]] += 1
                if new_cid in (0, 2):
                    has_cheating_or_phone = True

            if not new_lines:
                continue

            # Deduplicate identical images
            h = hashlib.md5(img_path.read_bytes()).hexdigest()[:12]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            samples.append({
                "img_path": img_path,
                "label_lines": new_lines,
                "group": f"{ds_root.name}_{extract_video_group(img_path.name)}",
                "priority": has_cheating_or_phone,
                "hash": h,
            })

    return samples, stats


def merge_datasets(
    raw_dir: str = "datasets_raw",
    output_dir: str = "datasets_merged",
    val_ratio: float = 0.20,
    include_existing: bool = True,
    seed: int = 42,
) -> Path:
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    extract_zips(raw_path)

    search_dirs = [raw_path]
    if include_existing and Path("Exam Proctoring.v1i.yolov8").exists():
        search_dirs.append(Path("Exam Proctoring.v1i.yolov8"))

    roots = find_dataset_roots(search_dirs)
    if not roots:
        raise FileNotFoundError(
            f"No datasets with data.yaml found in {search_dirs}. "
            "Place downloaded Roboflow YOLO zips or folders inside datasets_raw/."
        )

    print("=" * 70)
    print(f"Found {len(roots)} dataset(s) to merge:")
    all_samples: List[dict] = []
    total_stats = Counter()

    for r in roots:
        samples, stats = collect_samples(r)
        print(f"  - {r.name}: {len(samples)} unique images | labels={dict(stats)}")
        all_samples.extend(samples)
        total_stats.update(stats)

    if not all_samples:
        raise RuntimeError("No valid labeled samples found across datasets.")

    # Group-aware train/val split so frames from the same video stay in one split
    groups = defaultdict(list)
    for s in all_samples:
        groups[s["group"]].append(s)

    group_keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    target_val_count = max(1, int(len(all_samples) * val_ratio))
    train_samples, val_samples = [], []

    # If there are very few video groups (< 6), fall back to stratified image split
    if len(group_keys) < 6:
        rng.shuffle(all_samples)
        val_samples = all_samples[:target_val_count]
        train_samples = all_samples[target_val_count:]
    else:
        for gk in group_keys:
            if len(val_samples) < target_val_count:
                val_samples.extend(groups[gk])
            else:
                train_samples.extend(groups[gk])

    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)

    for split_name, split_list in [("train", train_samples), ("valid", val_samples)]:
        (out_path / split_name / "images").mkdir(parents=True, exist_ok=True)
        (out_path / split_name / "labels").mkdir(parents=True, exist_ok=True)

        for idx, item in enumerate(split_list):
            ext = item["img_path"].suffix.lower()
            base_name = f"{idx:05d}_{item['hash']}"
            shutil.copyfile(item["img_path"], out_path / split_name / "images" / f"{base_name}{ext}")
            (out_path / split_name / "labels" / f"{base_name}.txt").write_text(
                "\n".join(item["label_lines"]) + "\n", encoding="utf-8"
            )

    yaml_cfg = {
        "path": str(out_path.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(UNIFIED_CLASSES),
        "names": [UNIFIED_CLASSES[i] for i in range(len(UNIFIED_CLASSES))],
    }
    yaml_out = out_path / "data.yaml"
    with open(yaml_out, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False)

    print("=" * 70)
    print(f"Merged Dataset Ready: {yaml_out}")
    print(f"  Train images: {len(train_samples)}")
    print(f"  Valid images: {len(val_samples)}")
    print(f"  Total labels: {dict(total_stats)}")
    print("=" * 70)
    return yaml_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Roboflow/YOLO exam proctoring datasets")
    parser.add_argument("--raw-dir", default="datasets_raw", help="Folder with downloaded zip/folders")
    parser.add_argument("--out-dir", default="datasets_merged", help="Output merged YOLO dataset folder")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation split fraction")
    args = parser.parse_args()

    merge_datasets(raw_dir=args.raw_dir, output_dir=args.out_dir, val_ratio=args.val_ratio)
