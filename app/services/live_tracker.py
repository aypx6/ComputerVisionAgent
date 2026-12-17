"""Real-time Detect + Fast OpenCV Optical-Flow Tracking for live camera streams."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
import logging
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from app.config.settings import settings
from app.services.detection_merger import box_iou, normalize_label
from app.services.scene_analyzer import SceneAnalyzer
from app.services.targeting import annotate_spatial_and_targets, match_target_label

logger = logging.getLogger("vision_agent.live_tracker")

LK_PARAMS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
}


class _BoxKalmanFilter:
    """Constant-velocity 6-state Kalman filter tracking [cx, cy, w, h, vx, vy]."""

    _F = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.92, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.92],
        ],
        dtype=np.float64,
    )
    _H = np.eye(4, 6, dtype=np.float64)
    _Q = np.diag([0.5, 0.5, 0.5, 0.5, 2.0, 2.0])
    _R = np.diag([0.35, 0.35, 0.8, 0.8])
    _I6 = np.eye(6, dtype=np.float64)

    def __init__(self, bbox: dict[str, float]) -> None:
        self.x = self._bbox_to_state(bbox)
        # High initial velocity covariance allows fast frame-1 acquisition with zero lag,
        # while smoothing subsequent jitter across frames.
        self.P = np.diag([0.25, 0.25, 0.5, 0.5, 50.0, 50.0])

    @staticmethod
    def _bbox_to_state(bbox: dict[str, float]) -> np.ndarray:
        cx = (float(bbox["x1"]) + float(bbox["x2"])) * 0.5
        cy = (float(bbox["y1"]) + float(bbox["y2"])) * 0.5
        w = max(2.0, float(bbox["x2"]) - float(bbox["x1"]))
        h = max(2.0, float(bbox["y2"]) - float(bbox["y1"]))
        return np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float64)

    def update(self, measured_bbox: dict[str, float]) -> dict[str, float]:
        # Predict step
        x_pred = self._F @ self.x
        P_pred = self._F @ self.P @ self._F.T + self._Q

        # Measurement update
        z = self._bbox_to_state(measured_bbox)[:4]
        y = z - (self._H @ x_pred)
        S = self._H @ P_pred @ self._H.T + self._R
        K = np.linalg.solve(S.T, (P_pred @ self._H.T).T).T

        self.x = x_pred + (K @ y)
        self.P = (self._I6 - K @ self._H) @ P_pred
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])

        cx, cy, bw, bh = float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
        return {
            "x1": cx - bw * 0.5,
            "y1": cy - bh * 0.5,
            "x2": cx + bw * 0.5,
            "y2": cy + bh * 0.5,
        }


@dataclass
class _TrackState:
    tracking_id: int
    template: dict[str, Any]
    bbox: dict[str, float]
    points: np.ndarray
    kalman: _BoxKalmanFilter
    age_frames: int = 0
    seeded_at: float = 0.0


def _extract_box_points(gray: np.ndarray, bbox: dict[str, float]) -> np.ndarray:
    """Extract corner keypoints inside bbox, falling back to an interior grid."""
    h, w = gray.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox["x1"]))))
    y1 = max(0, min(h - 1, int(round(bbox["y1"]))))
    x2 = max(x1 + 2, min(w, int(round(bbox["x2"]))))
    y2 = max(y1 + 2, min(h, int(round(bbox["y2"]))))

    roi = gray[y1:y2, x1:x2]
    if roi.size > 0 and (x2 - x1) >= 8 and (y2 - y1) >= 8:
        corners = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=24,
            qualityLevel=0.01,
            minDistance=4,
            blockSize=5,
        )
        if corners is not None and len(corners) >= 4:
            pts = corners.astype(np.float32)
            pts[:, 0, 0] += float(x1)
            pts[:, 0, 1] += float(y1)
            return pts

    # Uniform grid fallback for low-texture surfaces.
    bw = max(2.0, float(x2 - x1))
    bh = max(2.0, float(y2 - y1))
    xs = np.linspace(x1 + 0.15 * bw, x2 - 0.15 * bw, 4, dtype=np.float32)
    ys = np.linspace(y1 + 0.15 * bh, y2 - 0.15 * bh, 4, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).reshape(-1, 1, 2)


def _clamp_box(bbox: dict[str, float], width: int, height: int) -> Optional[dict[str, float]]:
    x1 = max(0.0, min(float(width), float(bbox["x1"])))
    y1 = max(0.0, min(float(height), float(bbox["y1"])))
    x2 = max(0.0, min(float(width), float(bbox["x2"])))
    y2 = max(0.0, min(float(height), float(bbox["y2"])))
    if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
        return None
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def extract_motion_roi(
    prev_gray: Optional[np.ndarray],
    curr_gray: np.ndarray,
    tracked_boxes: Optional[list[dict[str, float]]] = None,
    *,
    diff_thresh: int = 24,
    margin: int = 24,
) -> Optional[tuple[int, int, int, int]]:
    """Compute a tight (x1, y1, x2, y2) active motion ROI on static CCTV feeds when <55% changed."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return None
    h, w = curr_gray.shape[:2]
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, mask = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)
    ys, xs = np.where(mask > 0)
    if len(xs) < 25:
        return None
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max())
    y2 = int(ys.max())
    for tb in tracked_boxes or []:
        x1 = min(x1, int(round(float(tb.get("x1", x1)))))
        y1 = min(y1, int(round(float(tb.get("y1", y1)))))
        x2 = max(x2, int(round(float(tb.get("x2", x2)))))
        y2 = max(y2, int(round(float(tb.get("y2", y2)))))

    rx1 = max(0, x1 - margin)
    ry1 = max(0, y1 - margin)
    rx2 = min(w, x2 + margin)
    ry2 = min(h, y2 + margin)
    area_ratio = float((rx2 - rx1) * (ry2 - ry1)) / float(max(1, w * h))
    if area_ratio >= 0.55 or (rx2 - rx1) < 48 or (ry2 - ry1) < 48:
        return None
    return (rx1, ry1, rx2, ry2)


def associate_boxes_hungarian(
    new_dets: list[dict[str, Any]],
    prev_dets: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.30,
    same_label_only: bool = True,
) -> list[tuple[int, int]]:
    """Optimal bipartite matching between new detections and previous tracks using Hungarian assignment."""
    if not new_dets or not prev_dets:
        return []
    n_new = len(new_dets)
    n_prev = len(prev_dets)
    cost = np.ones((n_new, n_prev), dtype=np.float64)

    for i, nd in enumerate(new_dets):
        n_lbl = normalize_label(str(nd.get("label", "")))
        for j, pd in enumerate(prev_dets):
            if same_label_only and normalize_label(str(pd.get("label", ""))) != n_lbl:
                continue
            iou = box_iou(nd, pd)
            if iou >= iou_threshold:
                cost[i, j] = 1.0 - iou

    matches: list[tuple[int, int]] = []
    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(cost)
        for i, j in zip(row_ind, col_ind):
            if (1.0 - cost[i, j]) >= iou_threshold and cost[i, j] < 1.0:
                matches.append((int(i), int(j)))
        return matches
    except Exception:
        used_prev: set[int] = set()
        for i in range(n_new):
            best_j = -1
            best_cost = 1.0 - iou_threshold + 1e-9
            for j in range(n_prev):
                if j in used_prev:
                    continue
                if cost[i, j] < best_cost:
                    best_cost = cost[i, j]
                    best_j = j
            if best_j >= 0:
                used_prev.add(best_j)
                matches.append((i, best_j))
        return matches


class OpticalFlowBoxTracker:
    """Tracks bounding boxes frame-to-frame using forward-backward Lucas-Kanade flow."""

    def __init__(
        self,
        *,
        max_fb_error: Optional[float] = None,
        max_unanchored_frames: Optional[int] = None,
        max_unanchored_seconds: Optional[float] = None,
    ) -> None:
        self.prev_gray: Optional[np.ndarray] = None
        self.frame_shape: Optional[tuple[int, int]] = None
        self.tracks: list[_TrackState] = []
        self._next_id = 1
        self.max_fb_error = (
            float(settings.live_fb_max_error)
            if max_fb_error is None
            else float(max_fb_error)
        )
        self.max_unanchored_frames = (
            int(settings.live_track_max_frames)
            if max_unanchored_frames is None
            else int(max_unanchored_frames)
        )
        self.max_unanchored_seconds = (
            float(settings.live_track_ttl_seconds)
            if max_unanchored_seconds is None
            else float(max_unanchored_seconds)
        )

    def reset(self) -> None:
        self.prev_gray = None
        self.frame_shape = None
        self.tracks = []

    def has_tracks(self) -> bool:
        return bool(self.tracks)

    def seed_gray(self, gray: np.ndarray, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Initialize tracks from AI detections on a grayscale frame."""
        self.prev_gray = gray
        self.frame_shape = gray.shape[:2]
        self.tracks = []

        now = time.monotonic()
        height, width = self.frame_shape
        seeded: list[dict[str, Any]] = []
        for det in detections:
            clamped = _clamp_box(det["bounding_box"], width, height)
            if clamped is None:
                continue
            tid = det.get("tracking_id")
            if tid is None:
                tid = self._next_id
                self._next_id += 1
            pts = _extract_box_points(gray, clamped)
            template = dict(det)
            template["tracking_id"] = tid
            template["bounding_box"] = clamped
            self.tracks.append(
                _TrackState(
                    tracking_id=tid,
                    template=template,
                    bbox=dict(clamped),
                    points=pts,
                    kalman=_BoxKalmanFilter(clamped),
                    age_frames=0,
                    seeded_at=now,
                )
            )
            seeded.append(dict(template))
        return seeded

    def step_gray(self, curr_gray: np.ndarray) -> list[dict[str, Any]]:
        """Advance all active tracks from prev_gray to curr_gray with FB-error & TTL checks."""
        curr_shape = curr_gray.shape[:2]
        shape_changed = self.frame_shape != curr_shape
        if self.prev_gray is None or shape_changed or not self.tracks:
            self.prev_gray = curr_gray
            self.frame_shape = curr_shape
            if shape_changed:
                self.tracks = []
            return []

        now = time.monotonic()
        height, width = curr_shape
        all_pts = np.concatenate([t.points for t in self.tracks], axis=0)
        next_pts, fwd_status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, all_pts, None, **LK_PARAMS
        )
        back_pts, bwd_status, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, self.prev_gray, next_pts, None, **LK_PARAMS
        )

        updated_tracks: list[_TrackState] = []
        results: list[dict[str, Any]] = []
        offset = 0

        for track in self.tracks:
            count = len(track.points)
            old_slice = track.points.reshape(-1, 2)
            new_slice = next_pts[offset:offset + count].reshape(-1, 2)
            back_slice = back_pts[offset:offset + count].reshape(-1, 2)
            fwd_st = fwd_status[offset:offset + count].reshape(-1)
            bwd_st = bwd_status[offset:offset + count].reshape(-1)
            offset += count

            track.age_frames += 1
            if self.max_unanchored_frames > 0 and track.age_frames > self.max_unanchored_frames:
                continue
            if self.max_unanchored_seconds > 0 and (now - track.seeded_at) > self.max_unanchored_seconds:
                continue

            fb_err = np.linalg.norm(back_slice - old_slice, axis=1)
            in_bounds = (
                (fwd_st == 1)
                & (bwd_st == 1)
                & np.isfinite(new_slice[:, 0])
                & np.isfinite(new_slice[:, 1])
                & np.isfinite(fb_err)
                & (fb_err <= self.max_fb_error)
                & (new_slice[:, 0] >= 0.0)
                & (new_slice[:, 0] <= float(width))
                & (new_slice[:, 1] >= 0.0)
                & (new_slice[:, 1] <= float(height))
            )
            valid_old = old_slice[in_bounds]
            valid_new = new_slice[in_bounds]
            if len(valid_new) < 2:
                continue

            deltas = valid_new - valid_old
            dx = float(np.median(deltas[:, 0]))
            dy = float(np.median(deltas[:, 1]))

            scale = 1.0
            if len(valid_new) >= 4:
                old_center = np.median(valid_old, axis=0)
                new_center = np.median(valid_new, axis=0)
                old_dist = np.linalg.norm(valid_old - old_center, axis=1)
                new_dist = np.linalg.norm(valid_new - new_center, axis=1)
                valid_ratios = old_dist > 2.0
                if np.any(valid_ratios):
                    raw_scale = float(np.median(new_dist[valid_ratios] / old_dist[valid_ratios]))
                    scale = max(0.88, min(1.14, raw_scale))

            b = track.bbox
            cx = (b["x1"] + b["x2"]) * 0.5 + dx
            cy = (b["y1"] + b["y2"]) * 0.5 + dy
            half_w = (b["x2"] - b["x1"]) * 0.5 * scale
            half_h = (b["y2"] - b["y1"]) * 0.5 * scale

            measured_bbox = {
                "x1": cx - half_w,
                "y1": cy - half_h,
                "x2": cx + half_w,
                "y2": cy + half_h,
            }
            filtered_bbox = track.kalman.update(measured_bbox)
            new_bbox = _clamp_box(filtered_bbox, width, height)
            if new_bbox is None:
                continue

            if len(valid_new) < 6:
                new_points = _extract_box_points(curr_gray, new_bbox)
            else:
                new_points = valid_new.reshape(-1, 1, 2).astype(np.float32)

            track.bbox = new_bbox
            track.points = new_points
            updated_tracks.append(track)

            item = dict(track.template)
            item["bounding_box"] = dict(new_bbox)
            item["tracking_id"] = track.tracking_id
            results.append(item)

        self.tracks = updated_tracks
        self.prev_gray = curr_gray
        return results

    def update(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return self.step_gray(gray)


class LiveStreamSession:
    """Coordinates background AI detection with immediate per-frame optical-flow tracking."""

    def __init__(
        self,
        agent: Any,
        profile: str = "comprehensive",
        targets: Optional[list[str]] = None,
        enable_tracking: bool = True,
    ) -> None:
        self.agent = agent
        self.profile = profile
        self.targets = list(targets or [])
        self.enable_tracking = enable_tracking

        self.tracker = OpticalFlowBoxTracker()
        self._gray_history: deque[tuple[int, np.ndarray]] = deque(maxlen=24)
        self._frame_seq = 0
        self._config_version = 0
        self._seeded_for_config = False
        self._discovered_labels: list[str] = []
        self._last_ai_thumb: Optional[np.ndarray] = None
        self._last_ai_at: float = 0.0
        self._scene_memory: dict[str, dict[str, Any]] = {}
        self._pending_confirmations: list[dict[str, Any]] = []

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._pending_job: Optional[tuple[int, np.ndarray, np.ndarray, str, list[str], int]] = None
        self._completed_ai: Optional[tuple[int, np.ndarray, dict[str, Any], int]] = None
        self._worker_busy = False
        self._last_meta: dict[str, Any] = {
            "inference_mode": "local",
            "models_used": [],
            "warnings": [],
        }

        self._worker = threading.Thread(
            target=self._ai_worker_loop,
            name="vision-live-detector",
            daemon=True,
        )
        self._worker.start()

    def update_config(
        self,
        *,
        profile: Optional[str] = None,
        targets: Optional[list[str]] = None,
        targets_provided: bool = False,
    ) -> None:
        with self._lock:
            if profile is not None:
                self.profile = profile
            if targets_provided:
                self.targets = list(targets or [])
            self._config_version += 1
            self._seeded_for_config = False
            self._discovered_labels = []
            self._last_ai_thumb = None
            self._last_ai_at = 0.0
            self._pending_job = None
            self._completed_ai = None
            self._pending_confirmations = []
            self.tracker.reset()

    def close(self) -> None:
        with self._lock:
            self._stop = True
        self._wake.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.0)

    def _run_agent(
        self,
        frame_bgr: np.ndarray,
        profile: str,
        targets: list[str],
        *,
        is_refresh: bool = False,
    ) -> dict[str, Any]:
        params = inspect.signature(self.agent.process_image).parameters
        accepts_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if targets and ("targets" in params or accepts_kw):
            kwargs["targets"] = targets
        if is_refresh and not targets and settings.live_open_fast_on_cpu:
            if "live_fast" in params or accepts_kw:
                kwargs["live_fast"] = True
            if self._discovered_labels and ("extra_candidates" in params or accepts_kw):
                kwargs["extra_candidates"] = list(self._discovered_labels)
        return self.agent.process_image(frame_bgr, profile, **kwargs)

    def _ai_worker_loop(self) -> None:
        while True:
            self._wake.wait()
            while True:
                with self._lock:
                    if self._stop:
                        return
                    job = self._pending_job
                    self._pending_job = None
                    if job is None:
                        self._wake.clear()
                        break
                    self._worker_busy = True

                seq, frame_bgr, gray, profile, targets, cfg_ver = job
                try:
                    result = self._run_agent(frame_bgr, profile, targets, is_refresh=True)
                except Exception as exc:
                    logger.exception("Background live detection failed")
                    result = {
                        "success": False,
                        "inference_mode": "local",
                        "models_used": [],
                        "targets": list(targets),
                        "detections": [],
                        "warnings": [f"Background detection failed: {exc}"],
                    }

                with self._lock:
                    self._worker_busy = False
                    if not self._stop and cfg_ver == self._config_version:
                        self._completed_ai = (seq, gray, result, cfg_ver)

    def _frame_thumb(self, gray: np.ndarray) -> np.ndarray:
        return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA)

    def _record_memory(self, detections: list[dict[str, Any]]) -> None:
        now = time.monotonic()
        ttl = max(5.0, float(settings.live_memory_ttl_seconds))
        expired = [k for k, v in self._scene_memory.items() if (now - v["last_seen_at"]) > ttl]
        for k in expired:
            del self._scene_memory[k]

        counts: dict[str, int] = {}
        directions: dict[str, Optional[str]] = {}
        display_labels: dict[str, str] = {}
        for det in detections:
            label = str(det.get("label") or "").strip()
            if not label:
                continue
            key = label.lower()
            counts[key] = counts.get(key, 0) + 1
            display_labels.setdefault(key, label)
            direction = (det.get("spatial") or {}).get("direction")
            if direction:
                directions[key] = direction

        for key, cnt in counts.items():
            prev = self._scene_memory.get(key)
            self._scene_memory[key] = {
                "label": display_labels[key],
                "count": cnt,
                "last_direction": directions.get(key) or (prev.get("last_direction") if prev else None),
                "last_seen_at": now,
                "observations": (prev["observations"] + 1) if prev else 1,
            }

    def get_scene_memory(self) -> list[dict[str, Any]]:
        """Return recently observed scene objects with recency and last known direction."""
        now = time.monotonic()
        ttl = max(5.0, float(settings.live_memory_ttl_seconds))
        items: list[dict[str, Any]] = []
        for entry in self._scene_memory.values():
            age = now - entry["last_seen_at"]
            if age > ttl:
                continue
            items.append({
                "label": entry["label"],
                "count": entry["count"],
                "last_direction": entry["last_direction"],
                "seconds_ago": round(age, 1),
                "observations": entry["observations"],
            })
        items.sort(key=lambda x: x["seconds_ago"])
        return items

    def _enqueue_if_needed(
        self,
        seq: int,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        profile: str,
        targets: list[str],
        cfg_ver: int,
    ) -> None:
        thumb = self._frame_thumb(gray)
        now = time.monotonic()
        threshold = float(settings.live_motion_gate_threshold)
        max_skip = float(settings.live_motion_max_skip_seconds)
        with self._lock:
            if self._stop:
                return
            has_tracks = bool(self.tracker.tracks)
            if (
                threshold > 0
                and has_tracks
                and self._last_ai_thumb is not None
                and (now - self._last_ai_at) < max_skip
            ):
                motion = float(np.mean(cv2.absdiff(thumb, self._last_ai_thumb)))
                if motion < threshold:
                    return
            self._last_ai_thumb = thumb
            self._last_ai_at = now
            self._pending_job = (seq, frame_bgr.copy(), gray, profile, list(targets), cfg_ver)
            self._wake.set()

    def _apply_confirmation_hysteresis(
        self,
        ai_detections: list[dict[str, Any]],
        targets: list[str],
    ) -> list[dict[str, Any]]:
        """Suppress single-frame weak false positives until seen across consecutive AI refreshes."""
        min_hits = max(1, int(settings.live_confirm_hits))
        min_conf = float(settings.live_confirm_min_conf)
        if min_hits <= 1 or not ai_detections:
            return ai_detections

        active_boxes = [
            {"label": t.template.get("label", ""), "bounding_box": t.bbox}
            for t in self.tracker.tracks
        ]
        confirmed: list[dict[str, Any]] = []
        next_pending: list[dict[str, Any]] = []

        for det in ai_detections:
            norm_lbl = normalize_label(det.get("label", ""))
            conf = det.get("confidence")
            is_high_conf = conf is not None and float(conf) >= min_conf
            is_target = bool(targets and match_target_label(str(det.get("label", "")), targets))
            already_tracked = any(
                normalize_label(ab["label"]) == norm_lbl and box_iou(det, ab) >= 0.35
                for ab in active_boxes
            )
            if is_high_conf or is_target or already_tracked:
                item = dict(det)
                item["track_hits"] = max(min_hits, int(item.get("track_hits", min_hits)))
                confirmed.append(item)
                continue

            # Weak unconfirmed candidate: check prior pending hits.
            prior_hits = 1
            for cand in self._pending_confirmations:
                if cand["label"] == norm_lbl and box_iou(det, cand["det"]) >= 0.35:
                    prior_hits = cand["hits"] + 1
                    break

            if prior_hits >= min_hits:
                item = dict(det)
                item["track_hits"] = prior_hits
                confirmed.append(item)
            else:
                next_pending.append({"label": norm_lbl, "det": det, "hits": prior_hits})

        self._pending_confirmations = next_pending
        return confirmed

    def _catch_up_tracker(
        self,
        ai_seq: int,
        ai_gray: np.ndarray,
        detections: list[dict[str, Any]],
        curr_seq: int,
        curr_gray: np.ndarray,
    ) -> list[dict[str, Any]]:
        prev_tracked = self.tracker.step_gray(curr_gray) if self.tracker.has_tracks() else []
        tracked = self.tracker.seed_gray(ai_gray, detections)
        if not tracked:
            return tracked

        if ai_seq != curr_seq:
            intermediate = [g for s, g in self._gray_history if ai_seq < s <= curr_seq]
            if not intermediate:
                tracked = self.tracker.step_gray(curr_gray)
            else:
                if len(intermediate) > 8:
                    indices = np.linspace(0, len(intermediate) - 1, 8, dtype=int)
                    intermediate = [intermediate[i] for i in indices]
                for step_gray in intermediate:
                    tracked = self.tracker.step_gray(step_gray)
                    if not tracked:
                        tracked = self.tracker.seed_gray(curr_gray, detections)
                        break

        # Smoothly blend re-anchored AI boxes with live optical-flow tracks using Hungarian assignment
        # and two-stage ByteTrack-style ID preservation.
        if prev_tracked and tracked:
            high_thresh = float(settings.live_confirm_min_conf)
            high_indices = [
                i for i, d in enumerate(tracked)
                if d.get("confidence") is None or float(d["confidence"]) >= high_thresh or d.get("is_target_match")
            ]
            low_indices = [i for i in range(len(tracked)) if i not in set(high_indices)]

            matched_pairs: list[tuple[int, int]] = []
            used_prev: set[int] = set()

            if high_indices:
                high_dets = [tracked[i] for i in high_indices]
                for hi, pj in associate_boxes_hungarian(high_dets, prev_tracked, iou_threshold=0.35):
                    orig_i = high_indices[hi]
                    matched_pairs.append((orig_i, pj))
                    used_prev.add(pj)

            rem_prev = [(j, prev_tracked[j]) for j in range(len(prev_tracked)) if j not in used_prev]
            if low_indices and rem_prev:
                low_dets = [tracked[i] for i in low_indices]
                rem_items = [p for _, p in rem_prev]
                for li, rj in associate_boxes_hungarian(low_dets, rem_items, iou_threshold=0.35):
                    orig_i = low_indices[li]
                    orig_pj = rem_prev[rj][0]
                    matched_pairs.append((orig_i, orig_pj))
                    used_prev.add(orig_pj)

            for idx, prev_j in matched_pairs:
                item = tracked[idx]
                prev_item = prev_tracked[prev_j]
                if prev_item.get("tracking_id") is not None:
                    item["tracking_id"] = prev_item["tracking_id"]
                iou = box_iou(item, prev_item)
                if iou >= 0.55:
                    pb = prev_item["bounding_box"]
                    nb = item["bounding_box"]
                    blended = {
                        k: round(0.70 * float(nb[k]) + 0.30 * float(pb[k]), 2)
                        for k in ("x1", "y1", "x2", "y2")
                    }
                    item["bounding_box"] = blended
                if idx < len(self.tracker.tracks):
                    self.tracker.tracks[idx].tracking_id = int(item.get("tracking_id") or self.tracker.tracks[idx].tracking_id)
                    self.tracker.tracks[idx].bbox = dict(item["bounding_box"])
                    self.tracker.tracks[idx].template["bounding_box"] = dict(item["bounding_box"])
                    self.tracker.tracks[idx].template["tracking_id"] = self.tracker.tracks[idx].tracking_id
        return tracked

    def _build_response(
        self,
        detections: list[dict[str, Any]],
        width: int,
        height: int,
        targets: list[str],
        tracking_mode: str,
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        # Copy detections so per-frame spatial updates don't mutate tracker templates.
        frame_dets = [{**d, "bounding_box": dict(d["bounding_box"])} for d in detections]
        frame_dets, found, target_results = annotate_spatial_and_targets(
            frame_dets, width, height, targets
        )
        for i, item in enumerate(frame_dets):
            item["class_id"] = i

        self._record_memory(frame_dets)
        scene = SceneAnalyzer.analyze(frame_dets)
        return {
            "success": True,
            "inference_mode": meta.get("inference_mode", "local"),
            "tracking_mode": tracking_mode,
            "models_used": list(meta.get("models_used", [])),
            "targets": list(targets),
            "found": found,
            "target_results": target_results,
            "detections": frame_dets,
            "scene": scene,
            "scene_memory": self.get_scene_memory(),
            "warnings": list(meta.get("warnings", [])),
        }

    def process_frame(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        height, width = frame_bgr.shape[:2]
        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        with self._lock:
            self._frame_seq += 1
            curr_seq = self._frame_seq
            self._gray_history.append((curr_seq, curr_gray))
            profile = self.profile
            targets = list(self.targets)
            cfg_ver = self._config_version
            need_initial_ai = not self._seeded_for_config or not self.enable_tracking
            completed = self._completed_ai
            if completed is not None and completed[3] == cfg_ver:
                self._completed_ai = None
            else:
                completed = None

        # First frame (or right after a target/profile change) runs synchronously
        # so the client and tests immediately receive real AI detections.
        if need_initial_ai:
            result = self._run_agent(frame_bgr, profile, targets, is_refresh=False)
            with self._lock:
                if cfg_ver == self._config_version:
                    self._seeded_for_config = True
                    self._last_ai_thumb = self._frame_thumb(curr_gray)
                    self._last_ai_at = time.monotonic()
                    self._record_memory(result.get("detections", []))
                    self._discovered_labels = list(dict.fromkeys(
                        str(d.get("label", "")).strip()
                        for d in result.get("detections", [])
                        if str(d.get("label", "")).strip()
                    ))[:15]
                    self._last_meta = {
                        "inference_mode": result.get("inference_mode", "local"),
                        "models_used": result.get("models_used", []),
                        "warnings": result.get("warnings", []),
                    }
                    if self.enable_tracking:
                        self.tracker.seed_gray(curr_gray, result.get("detections", []))
            enriched = dict(result)
            enriched.setdefault("tracking_mode", "ai_detection")
            enriched["scene_memory"] = self.get_scene_memory()
            return enriched

        # Re-anchor tracker whenever a background AI pass finishes.
        if completed is not None:
            ai_seq, ai_gray, ai_result, _ = completed
            self._last_meta = {
                "inference_mode": ai_result.get("inference_mode", "local"),
                "models_used": ai_result.get("models_used", []),
                "warnings": ai_result.get("warnings", []),
            }
            if ai_result.get("success", True):
                filtered_ai = self._apply_confirmation_hysteresis(
                    ai_result.get("detections", []), targets
                )
                detections = self._catch_up_tracker(
                    ai_seq,
                    ai_gray,
                    filtered_ai,
                    curr_seq,
                    curr_gray,
                )
            else:
                detections = self.tracker.step_gray(curr_gray)
            self._enqueue_if_needed(curr_seq, frame_bgr, curr_gray, profile, targets, cfg_ver)
            return self._build_response(
                detections,
                width,
                height,
                targets,
                "ai_reanchor",
                self._last_meta,
            )

        # Between AI refreshes, track existing boxes smoothly via optical flow.
        detections = self.tracker.step_gray(curr_gray)
        self._enqueue_if_needed(curr_seq, frame_bgr, curr_gray, profile, targets, cfg_ver)
        return self._build_response(
            detections,
            width,
            height,
            targets,
            "optical_flow",
            self._last_meta,
        )
