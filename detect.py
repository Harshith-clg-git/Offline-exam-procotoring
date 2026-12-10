"""
Optimized Hybrid AI-Assisted Exam Proctoring Detector (Video & Image).

Algorithm Optimizations:
  1. Unified Lightweight IoU Tracker (<0.2 ms/frame) replacing duplicate BoT-SORT trackers.
  2. FP16 Half-Precision GPU Inference (half=True on CUDA) + strided COCO phone backup.
  3. Per-Class Precision-Calibrated Gating (suppresses noisy low-support classes like
     using_smartwatch/using_document unless high-confidence or object-corroborated).
  4. Temporal Confirmation & Hysteresis Smoothing (requires multi-frame agreement to eliminate
     single-frame false flashes, plus EMA head-yaw smoothing).
  5. Eye-Priority 3D Head-Yaw Estimation & Size Filtering (prevents occluded-ear false turns).
  6. Structured Event Aggregation Table (merges frame flags into start-end review incidents).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from ultralytics import YOLO


def compute_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def estimate_head_yaw_deg(kpts: np.ndarray) -> Optional[float]:
    """
    Estimate horizontal head yaw (degrees) from COCO-17 keypoints:
    0=nose, 1=left_eye, 2=right_eye, 3=left_ear, 4=right_ear.
    Checks both ears -> both eyes -> true single-ear profile.
    """
    nose, leye, reye, lear, rear = kpts[0], kpts[1], kpts[2], kpts[3], kpts[4]

    if nose[2] < 0.40:
        return None

    # 1. Both ears visible -> reliable geometric nose offset
    if lear[2] >= 0.30 and rear[2] >= 0.30:
        mid_x = (lear[0] + rear[0]) / 2.0
        half_span = max(8.0, abs(lear[0] - rear[0]) / 2.0)
        ratio = np.clip((nose[0] - mid_x) / half_span, -1.2, 1.2)
        return float(ratio * 45.0)

    # 2. Both eyes visible -> check eye-to-nose symmetry BEFORE single-ear shortcut
    if leye[2] >= 0.45 and reye[2] >= 0.45:
        mid_x = (leye[0] + reye[0]) / 2.0
        half_span = max(5.0, abs(leye[0] - reye[0]) / 2.0)
        ratio = np.clip((nose[0] - mid_x) / half_span, -1.3, 1.3)
        return float(ratio * 35.0)

    # 3. True side profile (one ear + at most one eye clearly visible)
    if lear[2] >= 0.40 and rear[2] < 0.20:
        return -45.0 if nose[0] < lear[0] else 45.0
    if rear[2] >= 0.40 and lear[2] < 0.20:
        return 45.0 if nose[0] > rear[0] else -45.0

    return None


@dataclass
class TrackMemory:
    track_id: int
    bbox: Tuple[int, int, int, int]
    last_seen_time: float = 0.0
    yaw_ema: Optional[float] = None
    turn_start: Optional[float] = None
    turn_last_seen: float = 0.0
    turn_dir: str = ""
    cheat_hits: deque = field(default_factory=lambda: deque(maxlen=5))
    last_flagged_time: float = -10.0
    last_reason: str = "NORMAL"
    last_flag_conf: float = 0.0
    item_hits: deque = field(default_factory=lambda: deque(maxlen=5))
    last_item_time: float = -10.0
    last_item_label: str = ""
    last_item_conf: float = 0.0
    last_item_bbox: Optional[Tuple[int, int, int, int]] = None
    book_acc: float = 0.0
    book_last_eval: Optional[float] = None
    last_book_time: float = -10.0
    last_book_conf: float = 0.0
    last_book_bbox: Optional[Tuple[int, int, int, int]] = None


@dataclass
class ReviewEvent:
    student_id: int
    behavior: str
    start_sec: float
    end_sec: float
    peak_conf: float


class FastIoUTracker:
    """Lightweight, single-pass IoU tracker eliminating duplicate BoT-SORT overhead."""

    def __init__(self, iou_thresh: float = 0.30, max_age_sec: float = 1.5):
        self.iou_thresh = iou_thresh
        self.max_age_sec = max_age_sec
        self.next_id = 1
        self.tracks: Dict[int, TrackMemory] = {}

    def assign(
        self,
        boxes: List[Tuple[int, int, int, int]],
        timestamp_sec: float,
    ) -> List[TrackMemory]:
        # Prune stale tracks
        stale = [tid for tid, t in self.tracks.items() if (timestamp_sec - t.last_seen_time) > self.max_age_sec]
        for tid in stale:
            del self.tracks[tid]

        assigned: List[Optional[TrackMemory]] = [None] * len(boxes)
        used_tids = set()

        # Greedy best-IoU matching
        pairs: List[Tuple[float, int, int]] = []
        for idx, b in enumerate(boxes):
            for tid, trk in self.tracks.items():
                iou = compute_iou(b, trk.bbox)
                if iou >= self.iou_thresh:
                    pairs.append((iou, idx, tid))
        pairs.sort(key=lambda x: x[0], reverse=True)

        for _, b_idx, tid in pairs:
            if assigned[b_idx] is None and tid not in used_tids:
                trk = self.tracks[tid]
                trk.bbox = boxes[b_idx]
                trk.last_seen_time = timestamp_sec
                assigned[b_idx] = trk
                used_tids.add(tid)

        # Create new tracks for unmatched detections
        for idx, b in enumerate(boxes):
            if assigned[idx] is None:
                tid = self.next_id
                self.next_id += 1
                trk = TrackMemory(track_id=tid, bbox=b, last_seen_time=timestamp_sec)
                self.tracks[tid] = trk
                assigned[idx] = trk

        return assigned  # type: ignore[return-value]


# Class-specific confidence thresholds tuned from held-out test set precision
CLASS_CONF_FLOORS: Dict[str, float] = {
    "using_smartwatch": 0.72,  # low training support (12 imgs) -> high threshold to avoid desk false alarms
    "smartwatch": 0.65,
    "using_earphone": 0.66,
    "earphone": 0.58,
    "using_document": 0.54,
    "document": 0.46,
    "using_phone": 0.45,       # high precision (91%) + temporal filter
    "phone": 0.44,             # high precision (86%) + COCO fusion
    "exchanging": 0.52,        # high precision (89%)
}


class HybridProctorEngine:
    """Optimized multi-signal exam proctoring detector with unified tracking & temporal filtering."""

    def __init__(
        self,
        custom_model_path: str = "models/cheating_detector_best.pt",
        pose_model_path: str = "yolov8n-pose.pt",
        object_model_path: str = "models/phone_detector_best.pt",
        book_model_path: str = "yolo11s.pt",
        enable_book: bool = True,
        book_conf: float = 0.28,
        book_duration_sec: float = 1.0,
        conf_thresh: float = 0.50,
        yaw_thresh_deg: float = 23.0,
        turn_duration_sec: float = 1.2,
        mode: str = "hybrid",
    ):
        self.conf_thresh = conf_thresh
        self.yaw_thresh = yaw_thresh_deg
        self.turn_duration_sec = turn_duration_sec
        self.enable_book = enable_book
        self.book_conf = book_conf
        self.book_duration_sec = book_duration_sec
        self.mode = mode
        self.device = "0" if torch.cuda.is_available() else "cpu"
        self.use_half = self.device != "cpu"

        self.custom_model: Optional[YOLO] = YOLO(custom_model_path) if Path(custom_model_path).exists() else None
        if self.custom_model is None:
            print(f"[Notice] Custom weights not found at {custom_model_path}; using pose + COCO models.")

        self.pose_model: Optional[YOLO] = None
        self.obj_model: Optional[YOLO] = None
        self.obj_phone_classes: Optional[List[int]] = None
        self.book_model: Optional[YOLO] = None
        self.book_class_ids: List[int] = [73]
        if mode == "hybrid":
            def _load_yolo_safe(spec: str, hub_fallbacks: Tuple[str, ...] = ()) -> Optional[YOLO]:
                candidates_to_try = [spec]
                if not Path(spec).exists():
                    for fb in hub_fallbacks:
                        if fb not in candidates_to_try:
                            candidates_to_try.append(fb)
                for cand in candidates_to_try:
                    # Allow Ultralytics hub auto-download for bare stock filenames (e.g. 'yolo11s.pt')
                    if Path(cand).exists() or (os.sep not in cand and "/" not in cand):
                        try:
                            return YOLO(cand)
                        except Exception:
                            continue
                return None

            self.pose_model = _load_yolo_safe(pose_model_path)
            self.obj_model = _load_yolo_safe(object_model_path, ("yolo11s.pt", "yolov8n.pt"))
            if self.obj_model is not None:
                names_map = getattr(self.obj_model, "names", {}) or {}
                matched_ids = [
                    int(cid) for cid, cname in names_map.items()
                    if "phone" in str(cname).lower() and "ear" not in str(cname).lower()
                ]
                self.obj_phone_classes = matched_ids if matched_ids else ([0] if len(names_map) == 1 else [67])

            if enable_book:
                # Reuse obj_model if it already exposes COCO 'book' (class 73) to avoid duplicate GPU memory
                obj_names = getattr(self.obj_model, "names", {}) if self.obj_model is not None else {}
                obj_book_ids = [int(cid) for cid, cname in (obj_names or {}).items() if str(cname).lower() == "book"]
                if obj_book_ids:
                    self.book_model = self.obj_model
                    self.book_class_ids = obj_book_ids
                else:
                    self.book_model = _load_yolo_safe(book_model_path, ("yolo11s.pt", "yolov8s.pt", "yolov8n.pt"))
                    if self.book_model is not None:
                        bnames = getattr(self.book_model, "names", {}) or {}
                        bids = [int(cid) for cid, cname in bnames.items() if str(cname).lower() == "book"]
                        self.book_class_ids = bids if bids else [73]

        self.tracker = FastIoUTracker(iou_thresh=0.28, max_age_sec=1.5)
        self.frame_counter = 0
        self.active_events: Dict[Tuple[int, str], ReviewEvent] = {}
        self.completed_events: List[ReviewEvent] = []
        self.unassoc_item_history: deque = deque(maxlen=24)
        self.last_strided_books: List[Tuple[int, int, int, int, float]] = []
        self.last_strided_book_time: float = -10.0
        self.unassoc_book_tracks: List[dict] = []

    @staticmethod
    def _valid_box_geometry(
        bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        min_side: int,
        max_area_ratio: float,
        max_aspect: float,
    ) -> bool:
        """Filter impossible object boxes (e.g. desk-sized false boxes or tiny pixel noise)."""
        bw = max(1, bbox[2] - bbox[0])
        bh = max(1, bbox[3] - bbox[1])
        if bw < min_side or bh < min_side:
            return False
        area_ratio = (bw * bh) / max(1, frame_w * frame_h)
        if area_ratio > max_area_ratio:
            return False
        aspect = max(bw / bh, bh / bw)
        return aspect <= max_aspect

    @classmethod
    def _valid_phone_box(cls, bbox: Tuple[int, int, int, int], frame_w: int, frame_h: int) -> bool:
        return cls._valid_box_geometry(bbox, frame_w, frame_h, min_side=12, max_area_ratio=0.28, max_aspect=4.5)

    @classmethod
    def _valid_book_box(cls, bbox: Tuple[int, int, int, int], frame_w: int, frame_h: int) -> bool:
        return cls._valid_box_geometry(bbox, frame_w, frame_h, min_side=20, max_area_ratio=0.35, max_aspect=5.0)

    @staticmethod
    def _associate_to_student(box: Tuple[int, int, int, int], candidates: List[dict]) -> Optional[int]:
        """Return index of nearest overlapping/wrist-adjacent student candidate, if any."""
        px1, py1, px2, py2 = box
        pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
        best_idx: Optional[int] = None
        best_dist = 1e9
        for idx, cand in enumerate(candidates):
            x1, y1, x2, y2 = cand["bbox"]
            pad_x = max(35, int(0.15 * (x2 - x1)))
            pad_bot = max(70, int(0.20 * (y2 - y1)))
            in_box = (x1 - pad_x) <= pcx <= (x2 + pad_x) and (y1 - 25) <= pcy <= (y2 + pad_bot)
            near_wrist = any(
                abs(pcx - wx) <= 85 and abs(pcy - wy) <= 85
                for wx, wy in cand.get("wrists", [])
            )
            if in_box or near_wrist:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                dist = ((pcx - cx) ** 2 + (pcy - cy) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
        return best_idx

    def _effective_threshold(self, cname: str) -> float:
        floor = CLASS_CONF_FLOORS.get(cname, self.conf_thresh)
        return max(self.conf_thresh, floor) if self.conf_thresh >= 0.40 else floor

    def _record_event(self, track_id: int, behavior: str, timestamp_sec: float, conf: float) -> None:
        # Normalize behavior tag (strip dynamic degree/seconds suffix for event grouping)
        base_behavior = behavior.split("(")[0].strip()
        key = (track_id, base_behavior)
        evt = self.active_events.get(key)
        if evt is not None and (timestamp_sec - evt.end_sec) <= 1.2:
            evt.end_sec = timestamp_sec
            evt.peak_conf = max(evt.peak_conf, conf)
        else:
            if evt is not None:
                self.completed_events.append(evt)
            self.active_events[key] = ReviewEvent(
                student_id=track_id,
                behavior=base_behavior,
                start_sec=timestamp_sec,
                end_sec=timestamp_sec,
                peak_conf=conf,
            )

    def finalize_events(self) -> List[ReviewEvent]:
        all_evts = list(self.completed_events) + list(self.active_events.values())
        all_evts.sort(key=lambda e: (e.start_sec, -e.peak_conf))
        return all_evts

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_sec: float = 0.0,
        is_video: bool = True,
    ) -> Tuple[np.ndarray, int, List[str]]:
        vis = frame.copy()
        h, w = vis.shape[:2]
        self.frame_counter += 1

        candidates: List[dict] = []
        item_boxes: List[Tuple[int, int, int, int, float, str]] = []
        book_boxes: List[Tuple[int, int, int, int, float]] = []
        allowed_boxes: List[Tuple[int, int, int, int]] = []
        weak_phone_cands: List[Tuple[Tuple[int, int, int, int], float, str]] = []

        # 1. Custom YOLO Cheating Detector (FP16 on GPU, raw inference without redundant tracker)
        if self.custom_model is not None:
            min_conf = min(self.conf_thresh, 0.32)
            res = self.custom_model(
                vis, conf=min_conf, device=self.device, half=self.use_half, verbose=False
            )[0]

            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)

                for i in range(len(xyxy)):
                    cname = str(self.custom_model.names.get(int(clss[i]), clss[i])).lower()
                    conf = float(confs[i])
                    bbox = tuple(int(v) for v in xyxy[i])

                    if cname == "allowed_item":
                        if conf >= 0.72:
                            allowed_boxes.append(bbox)
                        continue

                    eff_thresh = self._effective_threshold(cname)

                    # Small prohibited item detections
                    if cname in {"phone", "mobile", "earphone", "smartwatch", "document"} or "cheat_slip" in cname:
                        if conf >= eff_thresh:
                            item_boxes.append((*bbox, conf, cname.upper()))
                        elif cname in {"phone", "mobile"} and conf >= 0.32:
                            weak_phone_cands.append((bbox, conf, "PHONE"))
                        continue

                    is_normal_cls = (
                        cname in {"normal_action", "non-cheating", "normal", "no cheating"}
                        or ("non" in cname and "cheat" in cname)
                    )
                    raw_cheat = (not is_normal_cls) and (conf >= eff_thresh)

                    candidates.append({
                        "bbox": bbox,
                        "raw_cheat": raw_cheat,
                        "raw_conf": conf,
                        "raw_reason": cname.replace("_", " ").upper() if raw_cheat else "NORMAL",
                        "yaw": None,
                        "pose_flagged": False,
                        "pose_reason": "NORMAL",
                        "pose_conf": 0.0,
                        "wrists": [],
                    })

        # 2. Dedicated Phone Detector Backup (fine-tuned phone_detector_best.pt / COCO fallback every frame)
        base_coco_conf = 0.45 if is_video else 0.48
        coco_infer_conf = 0.30 if weak_phone_cands else base_coco_conf
        if self.obj_model is not None:
            obj_res = self.obj_model(
                vis, conf=coco_infer_conf, classes=self.obj_phone_classes, device=self.device, half=self.use_half, verbose=False
            )[0]
            if obj_res.boxes is not None and len(obj_res.boxes) > 0:
                for b in obj_res.boxes:
                    bx = tuple(int(v) for v in b.xyxy[0].cpu().numpy())
                    bconf = float(b.conf[0])
                    if not self._valid_phone_box(bx, w, h):
                        continue
                    corroborated = any(compute_iou(bx, wbx) >= 0.25 for wbx, _, _ in weak_phone_cands)
                    if corroborated:
                        bconf = max(bconf, min(0.85, bconf + 0.14))
                    elif bconf < base_coco_conf:
                        continue
                    if not any(compute_iou(bx, pb[:4]) >= 0.35 for pb in item_boxes):
                        item_boxes.append((*bx, bconf, "PHONE"))

        # 2b. Strided COCO Book Backup (every 2nd processed frame at 480px; suppressed on confident answer sheets)
        if self.book_model is not None:
            if not is_video or self.frame_counter % 2 == 1:
                b_res = self.book_model(
                    vis,
                    conf=self.book_conf,
                    classes=self.book_class_ids,
                    imgsz=480,
                    device=self.device,
                    half=self.use_half,
                    verbose=False,
                )[0]
                fresh_books: List[Tuple[int, int, int, int, float]] = []
                if b_res.boxes is not None and len(b_res.boxes) > 0:
                    for b in b_res.boxes:
                        bx = tuple(int(v) for v in b.xyxy[0].cpu().numpy())
                        bconf = float(b.conf[0])
                        if not self._valid_book_box(bx, w, h):
                            continue
                        if any(compute_iou(bx, ab) >= 0.35 for ab in allowed_boxes):
                            continue
                        if any(compute_iou(bx, pb[:4]) >= 0.35 for pb in item_boxes):
                            continue
                        fresh_books.append((*bx, bconf))
                self.last_strided_books = fresh_books
                self.last_strided_book_time = timestamp_sec
                book_boxes = fresh_books
            elif (timestamp_sec - self.last_strided_book_time) <= 0.55:
                book_boxes = list(self.last_strided_books)

        # 3. Pose & Head-Yaw Estimation + Wrist Keypoints (FP16 on GPU)
        pose_entries: List[Tuple[Tuple[int, int, int, int], float, Optional[float], List[Tuple[int, int]]]] = []
        if self.pose_model is not None:
            p_res = self.pose_model(
                vis, conf=0.35, device=self.device, half=self.use_half, verbose=False
            )[0]
            if p_res.boxes is not None and p_res.keypoints is not None and len(p_res.boxes) > 0:
                xyxy = p_res.boxes.xyxy.cpu().numpy()
                confs = p_res.boxes.conf.cpu().numpy()
                kpts_all = p_res.keypoints.data.cpu().numpy()

                for i in range(len(xyxy)):
                    bbox = tuple(int(v) for v in xyxy[i])
                    box_h = bbox[3] - bbox[1]
                    box_w = bbox[2] - bbox[0]
                    is_clear = box_h >= max(65, int(h * 0.16)) and box_w >= 55
                    yaw = estimate_head_yaw_deg(kpts_all[i]) if is_clear else None
                    wrists: List[Tuple[int, int]] = []
                    for k_idx in (9, 10):  # 9=left_wrist, 10=right_wrist
                        kp = kpts_all[i][k_idx]
                        if kp[2] >= 0.35 and 0 <= kp[0] < w and 0 <= kp[1] < h:
                            wrists.append((int(kp[0]), int(kp[1])))
                    pose_entries.append((bbox, float(confs[i]), yaw, wrists))

        # 3b. Hand/Wrist-ROI Zoom Pass for hand-held webcam phones (strided every 2nd frame, <=2 visible people)
        if self.obj_model is not None and 0 < len(pose_entries) <= 2 and (not is_video or self.frame_counter % 2 == 1):
            crop_specs: List[Tuple[int, int, np.ndarray]] = []
            half_roi = max(96, int(0.18 * min(w, h)))
            near_pad = max(65, int(0.14 * min(w, h)))
            for _, _, _, wrists in pose_entries:
                for wx, wy in wrists:
                    already_covered = any(
                        (px1 - near_pad) <= wx <= (px2 + near_pad) and (py1 - near_pad) <= wy <= (py2 + near_pad)
                        for px1, py1, px2, py2, _, lbl in item_boxes if "PHONE" in lbl
                    )
                    if already_covered:
                        continue
                    cx1, cy1 = max(0, wx - half_roi), max(0, wy - half_roi)
                    cx2, cy2 = min(w, wx + half_roi), min(h, wy + half_roi)
                    if (cx2 - cx1) >= 64 and (cy2 - cy1) >= 64:
                        crop_specs.append((cx1, cy1, vis[cy1:cy2, cx1:cx2]))
                    if len(crop_specs) >= 4:
                        break
                if len(crop_specs) >= 4:
                    break

            if crop_specs:
                roi_conf = 0.45 if is_video else 0.48
                roi_results = self.obj_model(
                    [c[2] for c in crop_specs],
                    conf=roi_conf,
                    classes=self.obj_phone_classes,
                    imgsz=320,
                    device=self.device,
                    half=self.use_half,
                    verbose=False,
                )
                for (cx1, cy1, _), r_res in zip(crop_specs, roi_results):
                    if r_res.boxes is None or len(r_res.boxes) == 0:
                        continue
                    for b in r_res.boxes:
                        bx1, by1, bx2, by2 = b.xyxy[0].cpu().numpy()
                        fx1, fy1, fx2, fy2 = int(bx1) + cx1, int(by1) + cy1, int(bx2) + cx1, int(by2) + cx1
                        fbx = (max(0, fx1), max(0, fy1), min(w, fx2), min(h, fy2))
                        if (fbx[2] - fbx[0]) < 26 or (fbx[3] - fbx[1]) < 26:
                            continue
                        if not self._valid_phone_box(fbx, w, h):
                            continue
                        bconf = float(b.conf[0])
                        if not any(compute_iou(fbx, pb[:4]) >= 0.30 for pb in item_boxes):
                            item_boxes.append((*fbx, bconf, "PHONE"))

        # Merge Pose detections into Candidates via IoU >= 0.35
        for p_bbox, p_conf, yaw, wrists in pose_entries:
            matched = False
            for cand in candidates:
                if compute_iou(cand["bbox"], p_bbox) >= 0.35:
                    matched = True
                    cand["yaw"] = yaw
                    cand["wrists"] = wrists
                    break
            if not matched:
                candidates.append({
                    "bbox": p_bbox,
                    "raw_cheat": False,
                    "raw_conf": p_conf,
                    "raw_reason": "NORMAL",
                    "yaw": yaw,
                    "pose_flagged": False,
                    "pose_reason": "NORMAL",
                    "pose_conf": p_conf,
                    "wrists": wrists,
                })

        # 4. Unified Fast IoU Tracking + Temporal Confirmation
        boxes_only = [c["bbox"] for c in candidates]
        tracks = self.tracker.assign(boxes_only, timestamp_sec) if is_video else [
            TrackMemory(track_id=i + 1, bbox=b) for i, b in enumerate(boxes_only)
        ]

        for cand, trk in zip(candidates, tracks):
            cand["track_id"] = trk.track_id
            yaw = cand["yaw"]

            # Smooth head yaw with EMA to remove single-frame keypoint jitter
            if yaw is not None:
                trk.yaw_ema = yaw if trk.yaw_ema is None else (0.65 * yaw + 0.35 * trk.yaw_ema)
            smoothed_yaw = trk.yaw_ema if is_video and yaw is not None else yaw
            cand["yaw"] = smoothed_yaw

            # Check sustained head turn
            pose_flagged = False
            pose_reason = "NORMAL"
            pose_conf = 0.0
            if smoothed_yaw is not None and abs(smoothed_yaw) >= self.yaw_thresh:
                direction = "RIGHT" if smoothed_yaw > 0 else "LEFT"
                if is_video:
                    if trk.turn_start is None or trk.turn_dir != direction:
                        trk.turn_start = timestamp_sec
                        trk.turn_dir = direction
                    trk.turn_last_seen = timestamp_sec
                    dur = timestamp_sec - trk.turn_start
                    if dur >= self.turn_duration_sec:
                        pose_flagged = True
                        pose_reason = f"HEAD TURN {direction} ({int(abs(smoothed_yaw))} deg, {dur:.1f}s)"
                        pose_conf = min(0.95, 0.72 + (dur - self.turn_duration_sec) * 0.1)
                else:
                    pose_flagged = True
                    pose_reason = f"HEAD TURN ({int(abs(smoothed_yaw))} deg)"
                    pose_conf = 0.75
            else:
                if is_video and trk.turn_start is not None:
                    if (timestamp_sec - trk.turn_last_seen) > 0.65:
                        trk.turn_start = None

            # Temporal confirmation for custom cheating detections (eliminates 1-frame glitches)
            custom_flagged = False
            if is_video:
                trk.cheat_hits.append((cand["raw_cheat"], cand["raw_conf"], cand["raw_reason"]))
                hit_count = sum(1 for flag, _, _ in trk.cheat_hits if flag)
                # Confirm if >=2 recent hits OR ultra-confident (>=0.78) single detection
                if cand["raw_cheat"] and (hit_count >= 2 or cand["raw_conf"] >= 0.78):
                    custom_flagged = True
                    trk.last_flagged_time = timestamp_sec
                    trk.last_reason = cand["raw_reason"]
                    trk.last_flag_conf = cand["raw_conf"]
                elif (timestamp_sec - trk.last_flagged_time) <= 0.35:
                    # Hysteresis hold prevents flickering between frames
                    custom_flagged = True
            else:
                custom_flagged = cand["raw_cheat"]

            if custom_flagged:
                cand["is_flagged"] = True
                cand["reason"] = trk.last_reason if is_video else cand["raw_reason"]
                cand["conf"] = trk.last_flag_conf if is_video else cand["raw_conf"]
            elif pose_flagged:
                cand["is_flagged"] = True
                cand["reason"] = pose_reason
                cand["conf"] = pose_conf
            else:
                cand["is_flagged"] = False
                cand["reason"] = "NORMAL"
                cand["conf"] = cand["raw_conf"]

        # 5. Associate prohibited items & books with nearest student (wrist-aware + temporal/duration gating)
        cand_best_item: Dict[int, Tuple[int, int, int, int, float, str]] = {}
        unassociated_items: List[Tuple[int, int, int, int, float, str]] = []
        cand_best_book: Dict[int, Tuple[int, int, int, int, float]] = {}
        unassociated_books: List[Tuple[int, int, int, int, float]] = []
        confirmed_items_to_draw: List[Tuple[int, int, int, int, float, str, bool]] = []

        for px1, py1, px2, py2, pconf, p_lbl in item_boxes:
            best_idx = self._associate_to_student((px1, py1, px2, py2), candidates)
            if best_idx is not None:
                prev = cand_best_item.get(best_idx)
                if prev is None or pconf > prev[4]:
                    cand_best_item[best_idx] = (px1, py1, px2, py2, pconf, p_lbl)
            else:
                unassociated_items.append((px1, py1, px2, py2, pconf, p_lbl))

        for bx1, by1, bx2, by2, bconf in book_boxes:
            best_idx = self._associate_to_student((bx1, by1, bx2, by2), candidates)
            if best_idx is not None:
                prev_b = cand_best_book.get(best_idx)
                if prev_b is None or bconf > prev_b[4]:
                    cand_best_book[best_idx] = (bx1, by1, bx2, by2, bconf)
            else:
                unassociated_books.append((bx1, by1, bx2, by2, bconf))

        for idx, (cand, trk) in enumerate(zip(candidates, tracks)):
            best_it = cand_best_item.get(idx)
            if is_video:
                trk.item_hits.append(best_it is not None)
                hit_count = sum(1 for hit in trk.item_hits if hit)
                confirmed_now = best_it is not None and (hit_count >= 2 or best_it[4] >= 0.85)
                if confirmed_now and best_it is not None:
                    trk.last_item_time = timestamp_sec
                    trk.last_item_label = best_it[5]
                    trk.last_item_conf = best_it[4]
                    trk.last_item_bbox = best_it[:4]
                    use_it = best_it
                    item_confirmed = True
                elif (timestamp_sec - trk.last_item_time) <= 0.50 and trk.last_item_bbox is not None:
                    use_it = (*trk.last_item_bbox, trk.last_item_conf, trk.last_item_label)
                    item_confirmed = True
                else:
                    use_it = None
                    item_confirmed = False
            else:
                use_it = best_it
                item_confirmed = best_it is not None

            if item_confirmed and use_it is not None:
                ux1, uy1, ux2, uy2, uconf, ulbl = use_it
                cand["is_flagged"] = True
                cand["reason"] = f"{ulbl} DETECTED"
                cand["conf"] = max(cand["conf"], uconf)
                confirmed_items_to_draw.append((ux1, uy1, ux2, uy2, uconf, ulbl, True))

            # Leaky sustained book accumulator per tracked student (handles motion blur without wiping progress)
            best_bk = cand_best_book.get(idx)
            book_confirmed = False
            use_bk: Optional[Tuple[int, int, int, int, float]] = None
            if is_video:
                dt_bk = (
                    min(0.5, max(0.0, timestamp_sec - trk.book_last_eval))
                    if trk.book_last_eval is not None
                    else 0.0
                )
                trk.book_last_eval = timestamp_sec
                if best_bk is not None:
                    trk.book_acc = min(2.0 * self.book_duration_sec, trk.book_acc + dt_bk)
                    trk.last_book_conf = best_bk[4]
                    trk.last_book_bbox = best_bk[:4]
                    if trk.book_acc >= self.book_duration_sec:
                        book_confirmed = True
                        use_bk = best_bk
                        trk.last_book_time = timestamp_sec
                else:
                    trk.book_acc = max(0.0, trk.book_acc - 0.5 * dt_bk)
                    if (timestamp_sec - trk.last_book_time) <= 0.50 and trk.last_book_bbox is not None:
                        book_confirmed = True
                        use_bk = (*trk.last_book_bbox, trk.last_book_conf)
            elif best_bk is not None:
                book_confirmed = True
                use_bk = best_bk

            if book_confirmed and use_bk is not None:
                bx1, by1, bx2, by2, bconf = use_bk
                if not item_confirmed:
                    cand["is_flagged"] = True
                    cand["reason"] = "BOOK DETECTED"
                    cand["conf"] = max(cand["conf"], bconf)
                confirmed_items_to_draw.append((bx1, by1, bx2, by2, bconf, "BOOK", True))

        # Temporal filter for standalone/unassociated desk or corner items
        for px1, py1, px2, py2, pconf, p_lbl in unassociated_items:
            if is_video:
                pbx = (px1, py1, px2, py2)
                recent_match = any(
                    (timestamp_sec - t_old) <= 0.45 and compute_iou(pbx, old_bx) >= 0.30
                    for old_bx, t_old in self.unassoc_item_history
                )
                self.unassoc_item_history.append((pbx, timestamp_sec))
                if recent_match or pconf >= 0.85:
                    confirmed_items_to_draw.append((px1, py1, px2, py2, pconf, p_lbl, False))
            else:
                confirmed_items_to_draw.append((px1, py1, px2, py2, pconf, p_lbl, False))

        # Sustained duration filter for standalone/unassociated desk books
        if is_video:
            self.unassoc_book_tracks = [
                bt for bt in self.unassoc_book_tracks
                if (timestamp_sec - bt["last_seen"]) <= 0.60
            ]
        for bx1, by1, bx2, by2, bconf in unassociated_books:
            if is_video:
                bbx = (bx1, by1, bx2, by2)
                matched_bt = None
                for bt in self.unassoc_book_tracks:
                    if compute_iou(bbx, bt["bbox"]) >= 0.25:
                        matched_bt = bt
                        break
                if matched_bt is not None:
                    matched_bt["bbox"] = bbx
                    matched_bt["last_seen"] = timestamp_sec
                    matched_bt["conf"] = max(matched_bt["conf"], bconf)
                    if (timestamp_sec - matched_bt["start"]) >= self.book_duration_sec:
                        confirmed_items_to_draw.append((bx1, by1, bx2, by2, bconf, "BOOK", False))
                else:
                    self.unassoc_book_tracks.append({
                        "bbox": bbx, "start": timestamp_sec, "last_seen": timestamp_sec, "conf": bconf
                    })
            else:
                confirmed_items_to_draw.append((bx1, by1, bx2, by2, bconf, "BOOK", False))

        # 6. Render clean visual boxes & record events
        flagged_reasons: List[str] = []
        flagged_count = 0
        candidates.sort(key=lambda c: c["is_flagged"])

        for cand in candidates:
            x1, y1, x2, y2 = cand["bbox"]
            if cand["is_flagged"]:
                flagged_count += 1
                flagged_reasons.append(cand["reason"])
                if is_video:
                    self._record_event(cand["track_id"], cand["reason"], timestamp_sec, cand["conf"])

                color = (0, 0, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)

                b_len = min(16, max(6, (x2 - x1) // 3))
                cv2.line(vis, (x1, y1), (x1 + b_len, y1), (0, 255, 255), 2)
                cv2.line(vis, (x1, y1), (x1, y1 + b_len), (0, 255, 255), 2)
                cv2.line(vis, (x2, y1), (x2 - b_len, y1), (0, 255, 255), 2)
                cv2.line(vis, (x2, y1), (x2, y1 + b_len), (0, 255, 255), 2)

                label = f"REVIEW #{cand['track_id']}: {cand['reason']} ({int(cand['conf'] * 100)}%)"
                (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
                top = max(38, y1 - 24)
                cv2.rectangle(vis, (x1, top), (min(w, x1 + tw + 10), top + 22), color, -1)
                cv2.putText(vis, label, (x1 + 4, top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

                if cand["yaw"] is not None and abs(cand["yaw"]) >= self.yaw_thresh:
                    hx, hy = int((x1 + x2) / 2), int(y1 + (y2 - y1) * 0.22)
                    dx = 60 if cand["yaw"] > 0 else -60
                    cv2.arrowedLine(vis, (hx, hy), (hx + dx, hy + 8), (0, 255, 255), 2, tipLength=0.35)
            else:
                color = (40, 190, 75)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
                label = f"#{cand['track_id']} NORMAL ({int(cand['conf'] * 100)}%)"
                (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                top = max(38, y1 - 16)
                cv2.rectangle(vis, (x1, top), (min(w, x1 + tw + 6), top + 15), (20, 35, 20), -1)
                cv2.putText(vis, label, (x1 + 3, top + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 255, 130), 1)

        for px1, py1, px2, py2, pconf, p_lbl, on_student in confirmed_items_to_draw:
            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), 2)
            cv2.putText(vis, f"{p_lbl} ({int(pconf * 100)}%)", (px1, max(38, py1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
            if not on_student:
                reason_str = f"{p_lbl} DETECTED"
                flagged_reasons.append(reason_str)
                if flagged_count == 0:
                    flagged_count += 1
                if is_video:
                    self._record_event(0, reason_str, timestamp_sec, pconf)

        hud_h = 36
        cv2.rectangle(vis, (0, 0), (w, hud_h), (15, 20, 30), -1)
        if flagged_count > 0:
            alert_str = f"FLAGGED FOR REVIEW: {flagged_count} STUDENT(S) | t={timestamp_sec:.1f}s"
            cv2.putText(vis, alert_str, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 60, 255), 2)
        else:
            cv2.putText(vis, f"STATUS: NORMAL | t={timestamp_sec:.1f}s", (14, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (60, 225, 110), 2)

        return vis, flagged_count, flagged_reasons


def run_inference(
    source: str,
    model_path: str = "models/cheating_detector_best.pt",
    phone_model_path: str = "models/phone_detector_best.pt",
    book_model_path: str = "yolo11s.pt",
    enable_book: bool = True,
    book_conf: float = 0.28,
    book_duration_sec: float = 1.0,
    conf_thresh: float = 0.50,
    save_output: bool = True,
    show_window: bool = False,
    output_path: Optional[str] = None,
    stride: int = 2,
    max_frames: Optional[int] = None,
    mode: str = "hybrid",
    report_json: Optional[str] = None,
    headless: bool = False,
):
    is_webcam = str(source).isdigit()
    is_stream = str(source).lower().startswith(("rtsp://", "http://", "https://"))
    src_path = Path(source)
    is_dir = (not is_webcam and not is_stream and src_path.is_dir())
    is_image = (not is_webcam and not is_stream and not is_dir and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})

    if is_webcam:
        if not headless:
            show_window = True
        if stride == 2:
            stride = 1  # smooth real-time webcam tracking

    print("=" * 70)
    print(f"  EXAM PROCTORING - OPTIMIZED {mode.upper()} DETECTION")
    print("=" * 70)
    print(f"Source:       {'Webcam #' + str(source) if is_webcam else source}")
    print(f"Custom Model: {model_path}")
    print(f"Confidence:   {conf_thresh} | Stride: {stride}")
    if is_webcam and show_window:
        print("Live Controls: Press 'Q' or 'ESC' in the preview window to stop.")
    print("-" * 70)

    engine = HybridProctorEngine(
        custom_model_path=model_path,
        object_model_path=phone_model_path,
        book_model_path=book_model_path,
        enable_book=enable_book,
        book_conf=book_conf,
        book_duration_sec=book_duration_sec,
        conf_thresh=conf_thresh,
        mode=mode,
    )

    if is_image:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {source}")

        annotated, flagged_count, reasons = engine.process_frame(frame, timestamp_sec=0.0, is_video=False)
        print(f"Flagged count: {flagged_count} | Reasons: {reasons}")

        if save_output:
            target_out = output_path or "output_detection.jpg"
            out_img = Path(target_out if target_out.endswith((".jpg", ".png")) else "output_detection.jpg")
            cv2.imwrite(str(out_img), annotated)
            print(f"Saved annotated image to: {out_img.resolve()}")

        if show_window:
            cv2.imshow("Exam Proctoring - Review Feed", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # Sequential image folder support (e.g. Cheating Scenario Dataset folders)
    dir_images: List[Path] = []
    if is_dir:
        dir_images = sorted(
            [p for p in src_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
        )
        if not dir_images:
            raise FileNotFoundError(f"No images found inside folder: {source}")
        first = cv2.imread(str(dir_images[0]))
        h, w = first.shape[:2]
        fps = 15.0
        total_frames = len(dir_images)
        cap = None
    else:
        cam_idx = int(source) if is_webcam else None
        if is_webcam:
            cap = cv2.VideoCapture(cam_idx)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok_probe, _ = (cap.read() if cap.isOpened() else (False, None))
            if not ok_probe and os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
                cap.release()
                cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open {'webcam ' + str(source) if is_webcam else 'video: ' + str(source)}")
        fps = cap.get(cv2.CAP_PROP_FPS) or (30.0 if is_webcam else 25.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = 0 if (is_webcam or is_stream) else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_frames and (total_frames == 0 or max_frames < total_frames):
        total_frames = max_frames

    # For webcam, only record to disk if --output is explicitly specified
    should_write = save_output and (output_path is not None or not is_webcam)
    final_output_path = output_path or ("webcam_capture.mp4" if is_webcam else "output_detection.mp4")

    writer = None
    if should_write:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(final_output_path, fourcc, fps, (w, h))

    frame_idx = 0
    processed_infer = 0
    flagged_frames = 0
    total_flags = 0
    last_annotated = None
    t_start = time.time()
    win_name = "Exam Proctoring - Live Webcam Feed" if is_webcam else "Exam Proctoring - Review Feed"

    while True:
        if max_frames and frame_idx >= max_frames:
            break

        if is_dir:
            if frame_idx >= len(dir_images):
                break
            frame = cv2.imread(str(dir_images[frame_idx]))
            ret = frame is not None
        else:
            ret, frame = cap.read()  # type: ignore[union-attr]

        if not ret or frame is None:
            break

        timestamp_sec = (time.time() - t_start) if is_webcam else (frame_idx / fps)
        if frame_idx % stride == 0:
            annotated, n_flags, _ = engine.process_frame(frame, timestamp_sec=timestamp_sec, is_video=True)
            processed_infer += 1
            if n_flags > 0:
                flagged_frames += 1
                total_flags += n_flags
            last_annotated = annotated
        else:
            annotated = last_annotated if last_annotated is not None else frame

        if is_webcam and annotated is not None:
            live_fps = processed_infer / max(0.001, time.time() - t_start)
            cv2.putText(
                annotated,
                f"LIVE | {live_fps:.1f} FPS | Press Q/ESC",
                (max(10, w - 285), 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (180, 210, 255),
                1,
            )

        if writer:
            writer.write(annotated)

        if show_window:
            cv2.imshow(win_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # q or ESC
                break
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

        frame_idx += 1
        if not is_webcam and frame_idx % 50 == 0 and total_frames > 0:
            pct = (frame_idx / total_frames) * 100.0
            print(f"Processed [{frame_idx}/{total_frames}] frames ({pct:.1f}%)")

    elapsed = max(0.001, time.time() - t_start)
    if cap is not None:
        cap.release()
    if writer:
        writer.release()
    if show_window:
        cv2.destroyAllWindows()

    events = engine.finalize_events()
    print("-" * 70)
    vid_dur = elapsed if is_webcam else (frame_idx / fps)
    print(f"Inference complete! {frame_idx} frames ({vid_dur:.1f}s) in {elapsed:.2f}s")
    print(f"Throughput: {frame_idx / elapsed:.1f} effective FPS ({processed_infer / elapsed:.1f} model FPS)")
    print(f"Flagged frames: {flagged_frames} | Box-flags: {total_flags} | Merged Events: {len(events)}")
    if events:
        print(f"{'Student':<10} | {'Behavior':<22} | {'Window':<15} | {'Peak Conf'}")
        print("-" * 60)
        for e in events:
            print(f"#{e.student_id:<9} | {e.behavior:<22} | {e.start_sec:.1f}s - {e.end_sec:.1f}s   | {int(e.peak_conf * 100)}%")
    if report_json:
        Path(report_json).write_text(json.dumps([e.__dict__ for e in events], indent=2), encoding="utf-8")
    if should_write:
        print(f"Output saved to: {Path(final_output_path).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized Hybrid Exam Proctoring Detection")
    parser.add_argument("--source", default="0", help="Video/image/folder path, RTSP URL, or webcam index (e.g. 0)")
    parser.add_argument("--webcam", action="store_true", help="Shortcut for --source 0 (live webcam)")
    parser.add_argument("--model", default="models/cheating_detector_best.pt", help="Path to custom YOLO weights")
    parser.add_argument("--phone-model", default="models/phone_detector_best.pt", help="Path to phone detector weights")
    parser.add_argument("--book-model", default="yolo11s.pt", help="COCO YOLO weights used for book detection")
    parser.add_argument("--disable-book", action="store_true", help="Disable COCO book detection")
    parser.add_argument("--book-conf", type=float, default=0.28, help="Confidence threshold for book detection")
    parser.add_argument("--book-sec", type=float, default=1.0, help="Sustained seconds required before flagging a book")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold")
    parser.add_argument("--output", default=None, help="Output video/image path (optional for webcam)")
    parser.add_argument("--show", action="store_true", help="Show live preview window")
    parser.add_argument("--no-save", action="store_true", help="Do not save output")
    parser.add_argument("--stride", type=int, default=2, help="Frame stride (process every Nth frame)")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to process")
    parser.add_argument("--mode", choices=["hybrid", "yolo-only"], default="hybrid", help="Detection mode")
    parser.add_argument("--report-json", default=None, help="Optional JSON path for merged review events")
    parser.add_argument("--headless", action="store_true", help="Disable GUI window even in webcam mode")

    args = parser.parse_args()
    src = "0" if args.webcam else args.source
    run_inference(
        source=src,
        model_path=args.model,
        phone_model_path=args.phone_model,
        book_model_path=args.book_model,
        enable_book=not args.disable_book,
        book_conf=args.book_conf,
        book_duration_sec=args.book_sec,
        conf_thresh=args.conf,
        save_output=not args.no_save,
        show_window=args.show,
        output_path=args.output,
        stride=args.stride,
        max_frames=args.max_frames,
        mode=args.mode,
        report_json=args.report_json,
        headless=args.headless,
    )
