"""Lucas-Kanade optical-flow box tracker and Hungarian assignment."""

from __future__ import annotations

import time
from typing import Any, Optional

import cv2
import numpy as np

from app.config.settings import settings
from app.services.detection_merger import box_iou, normalize_label
from app.tracking.kalman import _BoxKalmanFilter, _TrackState, _clamp_box, _extract_box_points

LK_PARAMS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
}


def associate_boxes_hungarian(
    new_dets: list[dict[str, Any]],
    prev_dets: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.35,
    same_label_only: bool = True,
) -> list[tuple[int, int]]:
    """Optimal 1-to-1 IoU matching using Hungarian assignment with greedy fallback."""
    if not new_dets or not prev_dets:
        return []
    n_new, n_prev = len(new_dets), len(prev_dets)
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
