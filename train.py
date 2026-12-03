"""
Train Custom YOLO Model for Exam Proctoring (Cheating Detection).

Improvements over v1:
- Uses yolov8s.pt (or yolo11s.pt) instead of nano for far better small-head/phone accuracy
- Trains 50+ epochs with cosine LR, mixup, mosaic, rotation, and HSV augmentations
- Increases classification loss weight (cls=1.2) to reduce cheating -> non-cheating confusion
- Automatically picks datasets_merged/data.yaml if present, else Exam Proctoring.v1i.yolov8/data.yaml
- Checks NVIDIA GPU availability and warns if PyTorch is CPU-only
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
import torch
from ultralytics import YOLO


def check_gpu_status(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device

    if torch.cuda.is_available():
        return "0"

    # Check if NVIDIA GPU hardware exists even though torch lacks CUDA
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=3)
        if res.returncode == 0:
            print("[WARNING] NVIDIA GPU detected on this system, but PyTorch CPU-only build is installed!")
            print("          Training on CPU will be ~20x slower.")
            print("          To enable your RTX GPU, run:")
            print("          pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124\n")
    except Exception:
        pass
    return "cpu"


def train(
    data_yaml: str | None = None,
    base_model: str = "yolov8s.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch_size: int = 16,
    device: str = "auto",
    output_path: str = "models/cheating_detector_best.pt",
    run_name: str = "exam_cheating_model_v2",
    lr0: float = 0.005,
    cls_weight: float = 1.2,
    mixup: float = 0.15,
    optimizer: str = "auto",
):
    if data_yaml is None:
        candidates = [
            Path("datasets_prepared/exam_cheating_detection/data.yaml"),
            Path("Exam Cheating Detection.v1i.yolov8/data.yaml"),
            Path("datasets_merged/data.yaml"),
            Path("Exam Proctoring.v1i.yolov8/data.yaml"),
        ]
        data_yaml = str(next((p for p in candidates if p.exists()), candidates[-1]))

    print("=" * 70)
    print("  EXAM PROCTORING - IMPROVED MODEL TRAINING")
    print("=" * 70)

    dev = check_gpu_status(device)
    if dev == "cpu" and batch_size > 8:
        batch_size = 8

    print(f"Dataset:    {data_yaml}")
    print(f"Base Model: {base_model}")
    print(f"Epochs:     {epochs}")
    print(f"Image Size: {imgsz}")
    print(f"Batch Size: {batch_size}")
    print(f"Device:     {dev} ({'GPU: ' + torch.cuda.get_device_name(0) if dev != 'cpu' and torch.cuda.is_available() else 'CPU'})")
    print("-" * 70)

    model = YOLO(base_model)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        patience=15,
        imgsz=imgsz,
        batch=batch_size,
        device=dev,
        cos_lr=True,
        optimizer=optimizer,
        lr0=lr0,
        cls=cls_weight,
        box=7.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=mixup,
        amp=True,
        cache="disk",
        workers=2,
        project="runs/detect",
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    final_model_path = Path(output_path)
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    best_weights = Path(results.save_dir) / "weights" / "best.pt"

    if best_weights.exists():
        shutil.copyfile(best_weights, final_model_path)
        print("\n" + "=" * 70)
        print(f"TRAINING COMPLETE! Best model saved to: {final_model_path}")
        print("=" * 70)
    else:
        final_model_path = best_weights

    print("\nEvaluating model on validation set...")
    metrics = model.val()
    print("-" * 70)
    print(f"Class Names:       {list(metrics.names.values())}")
    print(f"Val mAP@50:        {metrics.box.map50:.4f}")
    print(f"Val mAP@50-95:     {metrics.box.map:.4f}")
    print(f"Val Precision:     {metrics.box.mp:.4f}")
    print(f"Val Recall:        {metrics.box.mr:.4f}")
    try:
        t_metrics = model.val(split="test")
        print(f"Test mAP@50:       {t_metrics.box.map50:.4f}")
        print(f"Test mAP@50-95:    {t_metrics.box.map:.4f}")
        print(f"Test Precision:    {t_metrics.box.mp:.4f}")
        print(f"Test Recall:       {t_metrics.box.mr:.4f}")
    except Exception:
        pass
    print("=" * 70)
    print(f"Training charts & confusion matrix saved in: {results.save_dir}")

    return str(final_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Exam Cheating Detection Model")
    parser.add_argument("--data", default=None, help="Path to data.yaml (defaults to datasets_merged/data.yaml if present)")
    parser.add_argument("--model", default="yolov8s.pt", help="Base model weights (e.g., yolov8s.pt, yolo11s.pt, yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (use 960 or 1280 for distant CCTV)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="auto", help="Device: 'auto', 'cpu', or '0'")
    parser.add_argument("--output", default="models/cheating_detector_best.pt", help="Output weights path")
    parser.add_argument("--name", default="exam_cheating_model_v2", help="YOLO run name under runs/detect")
    parser.add_argument("--lr0", type=float, default=0.005, help="Initial learning rate")
    parser.add_argument("--cls", type=float, default=1.2, help="Classification loss gain")
    parser.add_argument("--mixup", type=float, default=0.15, help="MixUp augmentation probability")
    parser.add_argument("--optimizer", default="auto", help="Optimizer (auto, AdamW, SGD)")

    args = parser.parse_args()
    train(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        output_path=args.output,
        run_name=args.name,
        lr0=args.lr0,
        cls_weight=args.cls,
        mixup=args.mixup,
        optimizer=args.optimizer,
    )
