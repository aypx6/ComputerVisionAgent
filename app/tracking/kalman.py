"""Kalman box smoother and keypoint extraction helpers for optical-flow tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np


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
        x_pred = self._F @ self.x
        P_pred = self._F @ self.P @ self._F.T + self._Q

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
