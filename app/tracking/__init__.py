"""Modular real-time tracking package (Kalman smoother, optical flow, live session)."""

from app.tracking.kalman import _BoxKalmanFilter, _TrackState
from app.tracking.optical_flow import (
    LK_PARAMS,
    OpticalFlowBoxTracker,
    associate_boxes_hungarian,
)
from app.tracking.session import LiveStreamSession

__all__ = [
    "LK_PARAMS",
    "LiveStreamSession",
    "OpticalFlowBoxTracker",
    "associate_boxes_hungarian",
    "_BoxKalmanFilter",
    "_TrackState",
]
