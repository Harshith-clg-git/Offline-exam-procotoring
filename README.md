# AI-Assisted Exam Proctoring System

A hybrid computer-vision exam proctoring detector supporting **live webcam feeds**, **classroom CCTV video files**, **RTSP streams**, and **image folders**, designed strictly as a **human-in-the-loop review tool** (`FLAGGED FOR REVIEW`).

---

## Features

- **Custom 11-Class Exam Behavior Model (`models/cheating_detector_best.pt`):** Fine-tuned `YOLO11s` model detecting cheating behaviors and prohibited items (`phone`, `using_phone`, `document`, `using_document`, `earphone`, `using_earphone`, `smartwatch`, `using_smartwatch`, `exchanging`, `normal_action`, `allowed_item`).
- **Dedicated Webcam & Exam Phone Detector (`models/phone_detector_best.pt`):** Specialized `YOLO11s` 1-class `phone` detector trained on front-facing webcam holds and classroom exam phones + hard negatives, boosting unseen webcam phone recall from `29.5%` to `79.5%` while keeping `93.9%` classroom accuracy.
- **Sustained Book Detection (`yolo11s.pt` COCO class `73`):** Strided COCO `book` pass with high-confidence answer-sheet (`allowed_item`) suppression and a leaky sustained presence timer (`--book-sec 1.0`, `--book-conf 0.28`, or `--disable-book`) to catch held/desk books while filtering brief paper movement.
- **Pose & Head-Yaw Estimation (`yolov8n-pose.pt`):** Geometric nose/eye/ear head-yaw tracking with EMA smoothing, sustained turn duration filtering, and wrist-ROI zoomed phone checks.
- **Temporal Confirmation & Hysteresis Smoothing:** Lightweight IoU tracking (`FastIoUTracker`) with multi-frame confirmation and hold timers to eliminate single-frame false flashes.
- **Multi-Device Ready:** Uses CUDA FP16 when an NVIDIA GPU is present, falls back cleanly to CPU, and auto-recovers on Windows webcams using DirectShow (`CAP_DSHOW`) if MSMF stalls.

---

## Project Files

- `detect.py` — Unified real-time hybrid inference engine (`HybridProctorEngine`) & CLI
- `train.py` — YOLO training & evaluation script (supports `--output`, `--optimizer`, `--lr0`, `--cls`, `--mixup`)
- `prepare_new_dataset.py` — Resizes and prepares classroom exam datasets for fast training
- `prepare_phone_dataset.py` — Builds the unified webcam + exam 1-class `phone` dataset
- `merge_datasets.py` — Merges multiple Roboflow/YOLO datasets with leakage-free grouping
- `models/cheating_detector_best.pt` — Trained 11-class exam detector weights
- `models/phone_detector_best.pt` — Trained dedicated phone detector weights

---

## Setup on Any Device

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

> **NVIDIA GPU users (recommended):** Install CUDA-enabled PyTorch so inference & training run on GPU instead of CPU:
> ```bash
> pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
> ```
> On first run, Ultralytics will automatically download `yolov8n-pose.pt` and `yolo11s.pt` if not already cached.

---

## Usage

### 1. Live Webcam Proctoring
```bash
python detect.py --webcam --show
```
Save an annotated webcam recording + JSON review log:
```bash
python detect.py --webcam --show --output webcam_review.mp4 --report-json events.json
```

### 2. Video File / Classroom CCTV Analysis
```bash
python detect.py --source exam_video.mp4 --output annotated_output.mp4 --report-json events.json
```

### 3. Image or Folder Batch Analysis
```bash
python detect.py --source path/to/frames_folder --output annotated_folder.mp4
```

### 4. Retraining
```bash
python train.py --data datasets_prepared/exam_cheating_detection/data.yaml --model yolo11s.pt --epochs 50 --device auto
```
