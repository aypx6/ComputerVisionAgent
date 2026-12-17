"""Threaded live camera session pairing background AI detection with optical-flow tracking."""

from __future__ import annotations

from collections import deque
import inspect
import logging
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from app.config.settings import settings
from app.services.detection_merger import box_iou, normalize_label
from app.services.targeting import annotate_spatial_and_targets, match_target_label, summarize_scene
from app.tracking.optical_flow import OpticalFlowBoxTracker, associate_boxes_hungarian

logger = logging.getLogger("vision_agent.live_tracker")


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

    @staticmethod
    def _extract_meta(result: dict[str, Any]) -> dict[str, Any]:
        return {
            "inference_mode": result.get("inference_mode", "local"),
            "models_used": result.get("models_used", []),
            "warnings": result.get("warnings", []),
        }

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
                    self.tracker.tracks[idx].tracking_id = int(
                        item.get("tracking_id") or self.tracker.tracks[idx].tracking_id
                    )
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
        frame_dets = [{**d, "bounding_box": dict(d["bounding_box"])} for d in detections]
        frame_dets, found, target_results = annotate_spatial_and_targets(
            frame_dets, width, height, targets
        )
        for i, item in enumerate(frame_dets):
            item["class_id"] = i

        self._record_memory(frame_dets)
        scene = summarize_scene(frame_dets)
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
                    self._last_meta = self._extract_meta(result)
                    if self.enable_tracking:
                        self.tracker.seed_gray(curr_gray, result.get("detections", []))
            enriched = dict(result)
            enriched.setdefault("tracking_mode", "ai_detection")
            enriched["scene_memory"] = self.get_scene_memory()
            return enriched

        if completed is not None:
            ai_seq, ai_gray, ai_result, _ = completed
            self._last_meta = self._extract_meta(ai_result)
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
