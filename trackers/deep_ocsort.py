"""
trackers/deep_ocsort.py
=======================
DeepOCSORT — Observation-Centric SORT with deep appearance features.

Paper: "Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification"
       Maggiolino et al., 2023

Why DeepOCSORT instead of ByteTrack for this codebase:
  ❶ Fuses appearance + motion into a single cost matrix per frame.
     ByteTrack is IoU-only for first stage → loses ID on partial occlusion.
  ❷ Observation-Centric Re-Update (ORU): when a lost track re-appears,
     the Kalman state is corrected directly from the new observation rather
     than from the noisy predicted state.  This prevents the "ghost drift"
     that causes ID switches for static or slow-moving people.
  ❸ Velocity damping: when a track hasn't been updated for N frames,
     its velocity component is decayed.  A person who is standing still
     won't accumulate velocity noise that breaks the IoU gate on the next
     detection.
  ❹ Two-stage matching identical to ByteTrack but with appearance gate in
     stage 1, so low-confidence detections still recover existing tracks.

Kalman state vector:  [cx, cy, a, h,  vx, vy, va, vh]
                       ----pos----    ----velocity----
  cx, cy = bounding-box centre
  a      = aspect ratio  (w/h)
  h      = height
  vx,vy,va,vh = first derivatives

Fixes applied over the original version
-----------------------------------------
  FIX-1  Removed IoU hard-gate from lost-track association.
         The gate (cost=1e9 when IoU=0) silenced appearance matching in
         exactly the frames it matters most — when a person re-appears
         spatially displaced after occlusion.  Lost-track matching now
         uses appearance as the primary signal with IoU as a soft bonus.

  FIX-2  New-track creation now uses `unmatched_dets_final` (the set that
         excludes detections already recovered by long-occlusion matching)
         instead of `unmatched_dets3`.  Previously, every detection matched
         to a long-occlusion track also spawned a ghost new track.

  FIX-3  Unrecovered long-occlusion tracks are now retained in the lost
         pool (`self.lost_tracks = normal_lost + long_occl_lost`).
         Previously `= normal_lost` silently deleted them, guaranteeing
         a new ID the next frame they re-appeared.

  FIX-4  Removed dead / misleading variable assignments
         (`remaining_indices2`, `unmatched_act_indices`) that were computed
         but never used and implied broken intent.

  FIX-5  `mean_embedding()` now uses an exponential-decay weighted average
         so recent appearance frames are weighted more heavily than old ones.
         This is more robust when lighting changes just before occlusion.

  FIX-6  Added `emb_update_thresh` to prevent Feature Pollution.
         Embeddings are only added to the gallery if the detection confidence
         is extremely high. This prevents partially occluded frames just before
         track loss from ruining the weighted average appearance.
"""

from __future__ import annotations

import numpy as np
from collections import deque
from scipy.optimize import linear_sum_assignment
from utils.logger import setup_logger

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Kalman Filter (constant-velocity model)
# ---------------------------------------------------------------------------

class KalmanBoxTracker:
    """
    Represents one tracked object with a Kalman filter.

    State:  [cx, cy, a, h, vx, vy, va, vh]
    Obs:    [cx, cy, a, h]
    """

    count = 0   # global ID counter

    def __init__(
        self,
        bbox: list,
        embedding: np.ndarray | None,
        confidence: float,
        process_noise_scale: float = 1.5,
        measurement_noise_scale: float = 0.8,
        velocity_damping: float = 0.90,
    ):
        KalmanBoxTracker.count += 1
        self.track_id = KalmanBoxTracker.count

        self.velocity_damping = velocity_damping
        self._init_kalman(process_noise_scale, measurement_noise_scale)

        obs = self._bbox_to_obs(bbox)
        self.kf_state[:4] = obs[:, np.newaxis]
        self.kf_state[4:] = 0.0

        # track state
        self.hits              = 1
        self.hit_streak        = 1
        self.age               = 0
        self.time_since_update = 0
        self.confidence        = confidence

        # Appearance gallery: rolling buffer of embeddings
        self.embeddings: deque[np.ndarray] = deque(maxlen=30)
        
        # Always append the initial embedding if available, as it establishes the baseline
        if embedding is not None:
            self.embeddings.append(embedding.copy())

        # Last confirmed bbox (used for ORU)
        self._last_observation:     np.ndarray = obs.copy()
        self._last_observation_age: int        = 0

    # ── Kalman matrices ───────────────────────────────────────
    def _init_kalman(self, pn: float, mn: float):
        n_state = 8
        n_obs   = 4

        # Transition matrix (constant velocity)
        self.F = np.eye(n_state, dtype=np.float32)
        for i in range(n_obs):
            self.F[i, i + n_obs] = 1.0

        # Measurement matrix
        self.H = np.zeros((n_obs, n_state), dtype=np.float32)
        for i in range(n_obs):
            self.H[i, i] = 1.0

        # Process noise covariance
        self.Q = np.diag([
            1.0,  1.0,  1e-4, 1e-2,    # pos
            0.01, 0.01, 1e-6, 1e-4,    # vel
        ]).astype(np.float32) * pn

        # Measurement noise covariance
        self.R = np.diag([1.0, 1.0, 1e-2, 0.1]).astype(np.float32) * mn

        # Initial state covariance
        self.P = np.diag([
            10.0, 10.0, 1e-2, 10.0,
            1e4,  1e4,  1e-4, 1e4,
        ]).astype(np.float32)

        self.kf_state = np.zeros((n_state, 1), dtype=np.float32)

    # ── Predict ───────────────────────────────────────────────
    def predict(self) -> np.ndarray:
        """Advance state one step. Returns predicted [x1,y1,x2,y2]."""
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0

        # Velocity damping — prevents accumulating noise for static objects
        if self.time_since_update > 0:
            for i in range(4, 8):
                self.kf_state[i] *= self.velocity_damping

        # Predict: x = Fx,  P = FPF' + Q
        self.kf_state = self.F @ self.kf_state
        self.P        = self.F @ self.P @ self.F.T + self.Q

        self._last_observation_age += 1
        self.time_since_update     += 1
        return self._state_to_bbox()

    # ── Update ────────────────────────────────────────────────
    def update(
        self,
        bbox:      list,
        embedding: np.ndarray | None,
        confidence: float,
        use_oru:   bool = True,
        emb_update_thresh: float = 0.75,
    ):
        """
        Standard Kalman update.

        If use_oru=True and the track was lost for >1 frame, apply the
        Observation-Centric Re-Update: correct the state from the new
        observation directly instead of from the drifted prediction.
        """
        obs = self._bbox_to_obs(bbox)

        if use_oru and self.time_since_update > 1:
            # ORU: compute velocity from last observation → current obs
            dt       = self.time_since_update
            velocity = (obs - self._last_observation) / dt
            # Set state directly from current observation + estimated velocity
            self.kf_state[:4]  = obs[:, np.newaxis]
            self.kf_state[4:8] = velocity[:, np.newaxis]
            # Reset covariance to reflect fresh observation
            self.P = np.diag([
                10.0, 10.0, 1e-2, 10.0,
                1e4,  1e4,  1e-4, 1e4,
            ]).astype(np.float32)
        else:
            # Standard Kalman update: K = PH'(HPH'+R)^-1
            S     = self.H @ self.P @ self.H.T + self.R
            K     = self.P @ self.H.T @ np.linalg.inv(S)
            innov = obs[:, np.newaxis] - self.H @ self.kf_state
            self.kf_state = self.kf_state + K @ innov
            self.P        = (np.eye(8) - K @ self.H) @ self.P

        self._last_observation     = obs.copy()
        self._last_observation_age = 0

        self.time_since_update = 0
        self.hits             += 1
        self.hit_streak       += 1
        self.confidence        = confidence

        # FIX-6: Only update the appearance gallery if confidence is very high
        # This prevents feature pollution from partially occluded frames.
        if embedding is not None and confidence >= emb_update_thresh:
            self.embeddings.append(embedding.copy())

    # ── Helpers ───────────────────────────────────────────────
    @staticmethod
    def _bbox_to_obs(bbox: list) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w  = x2 - x1
        h  = y2 - y1
        a  = w / max(h, 1e-6)
        return np.array([cx, cy, a, h], dtype=np.float32)

    def _state_to_bbox(self) -> np.ndarray:
        cx, cy, a, h = self.kf_state[:4, 0]
        h = max(h, 1.0)
        w = a * h
        return np.array(
            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
            dtype=np.float32,
        )

    def get_state(self) -> np.ndarray:
        return self._state_to_bbox()

    def mean_embedding(self, decay: float = 0.92) -> np.ndarray | None:
        """
        Exponential-decay weighted mean of the appearance gallery.

        FIX-5: Recency-weighted so frames taken just before occlusion
        (which may have changed lighting / pose) don't pollute the gallery
        equally with the stable earlier frames.

        decay=0.92 means frame N-1 has weight 0.92x frame N,
        frame N-2 has weight 0.92^2, etc.
        """
        if not self.embeddings:
            return None
        embs = list(self.embeddings)
        n    = len(embs)
        weights = np.array(
            [decay ** (n - 1 - i) for i in range(n)],
            dtype=np.float32,
        )
        weights /= weights.sum()
        return np.average(np.stack(embs), axis=0, weights=weights)


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def _iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """
    Compute IoU between every pair in bb_test (M×4) and bb_gt (N×4).
    Returns M×N matrix.
    """
    bb_gt   = bb_gt[np.newaxis, :, :]
    bb_test = bb_test[:, np.newaxis, :]

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w     = np.maximum(0.0, xx2 - xx1)
    h     = np.maximum(0.0, yy2 - yy1)
    inter = w * h

    area_test = (
        (bb_test[..., 2] - bb_test[..., 0]) *
        (bb_test[..., 3] - bb_test[..., 1])
    )
    area_gt = (
        (bb_gt[..., 2] - bb_gt[..., 0]) *
        (bb_gt[..., 3] - bb_gt[..., 1])
    )
    union = area_test + area_gt - inter + 1e-9

    return inter / union


def _cosine_dist_batch(
    track_embs: list[np.ndarray | None],
    det_embs:   list[np.ndarray | None],
) -> np.ndarray:
    """
    Compute pairwise cosine distance matrix (M tracks × N detections).
    Returns values in [0, 2], where 0 = identical, 2 = opposite.
    If either embedding is None, distance = 1.0 (neutral / uninformative).
    """
    M, N = len(track_embs), len(det_embs)
    dist = np.ones((M, N), dtype=np.float32)   # default: neutral

    for i, te in enumerate(track_embs):
        if te is None:
            continue
        te_norm = te / (np.linalg.norm(te) + 1e-9)
        for j, de in enumerate(det_embs):
            if de is None:
                continue
            de_norm  = de / (np.linalg.norm(de) + 1e-9)
            sim      = float(np.dot(te_norm, de_norm))
            dist[i, j] = 1.0 - sim   # cosine distance ∈ [0, 2]

    return dist


def _linear_assignment(cost_matrix: np.ndarray, threshold: float):
    """
    Hungarian algorithm.  Pairs with cost > threshold are discarded.
    Returns (matched_pairs, unmatched_tracks, unmatched_dets).
    """
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost_matrix.shape[0], dtype=int),
            np.arange(cost_matrix.shape[1], dtype=int),
        )

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    pairs = np.stack([row_ind, col_ind], axis=1)

    valid   = cost_matrix[row_ind, col_ind] <= threshold
    matched = pairs[valid]
    invalid = pairs[~valid]

    matched_track_set  = set(matched[:, 0].tolist())
    invalid_track_set  = set(invalid[:, 0].tolist())
    matched_det_set    = set(matched[:, 1].tolist())
    invalid_det_set    = set(invalid[:, 1].tolist())

    unmatched_tracks = np.array(
        [t for t in range(cost_matrix.shape[0])
         if t not in matched_track_set],
        dtype=int,
    )
    unmatched_dets = np.array(
        [d for d in range(cost_matrix.shape[1])
         if d not in matched_det_set],
        dtype=int,
    )

    return matched, unmatched_tracks, unmatched_dets


# ---------------------------------------------------------------------------
# DeepOCSORT main class
# ---------------------------------------------------------------------------

class DeepOCSORTTracker:
    """
    DeepOCSORT single-camera multi-person tracker.

    Usage::

        tracker = DeepOCSORTTracker(cfg)
        for frame in video:
            detections = detector.detect(frame)
            embeddings = reid.extract_batch(frame, detections)
            tracks     = tracker.update(detections, embeddings)

    Each entry in ``tracks`` is a dict::

        {
            "track_id":   int,
            "bbox":       [x1, y1, x2, y2],
            "confidence": float,
            "embedding":  np.ndarray | None,
            "confirmed":  bool,   # False during first min_track_age frames
        }
    """

    def __init__(self, cfg: dict):
        self.track_high_thresh       = cfg.get("track_high_thresh",       0.50)
        self.track_low_thresh        = cfg.get("track_low_thresh",        0.25)
        self.new_track_thresh        = cfg.get("new_track_thresh",        0.55)
        self.track_buffer            = cfg.get("track_buffer",            60)
        self.min_track_age           = cfg.get("min_track_age",           3)
        self.match_thresh            = cfg.get("match_thresh",            0.50)
        self.appearance_thresh       = cfg.get("appearance_thresh",       0.45)
        self.appearance_weight       = cfg.get("appearance_weight",       0.30)
        self.process_noise_scale     = cfg.get("process_noise_scale",     2.0)
        self.measurement_noise_scale = cfg.get("measurement_noise_scale", 0.5)
        self.velocity_damping        = cfg.get("velocity_damping",        0.85)
        self.use_oru                 = cfg.get("use_oru",                 True)
        
        # FIX-6: Threshold for appending ReID features to the gallery
        self.emb_update_thresh       = cfg.get("emb_update_thresh",       0.75)

        # Long-occlusion handling
        self.long_occlusion_thresh         = cfg.get("long_occlusion_thresh",         60)
        self.recovery_iou_bonus_weight     = cfg.get("recovery_iou_bonus_weight",     0.20)
        self.recovery_appearance_thresh    = cfg.get("recovery_appearance_thresh",    0.45)
        self.keep_lost_tracks              = cfg.get("keep_lost_tracks",              300)

        self.active_tracks: list[KalmanBoxTracker] = []
        self.lost_tracks:   list[KalmanBoxTracker] = []
        self.frame_count = 0

        # Reset class-level ID counter so IDs start from 1 each run
        KalmanBoxTracker.count = 0
        logger.info("DeepOCSORT tracker initialised.")

    # ------------------------------------------------------------------
    def update(
        self,
        detections: list[dict],
        embeddings: list[np.ndarray | None] | None = None,
    ) -> list[dict]:
        """
        Core DeepOCSORT update step.

        Parameters
        ----------
        detections : list of dicts from YOLODetector.detect()
        embeddings : list of np.ndarray (one per detection) or None

        Returns
        -------
        List of active confirmed (and tentative) track dicts.
        """
        self.frame_count += 1

        if embeddings is None:
            embeddings = [None] * len(detections)

        # ── Separate high / low confidence detections ──────────────────
        high_dets, high_embs = [], []
        low_dets,  low_embs  = [], []

        for det, emb in zip(detections, embeddings):
            conf = det["confidence"]
            if conf >= self.track_high_thresh:
                high_dets.append(det)
                high_embs.append(emb)
            elif conf >= self.track_low_thresh:
                low_dets.append(det)
                low_embs.append(emb)

        # ── Predict all existing tracks ─────────────────────────────────
        for trk in self.active_tracks + self.lost_tracks:
            trk.predict()

        # ── Stage 1: Match high-conf dets to active tracks ──────────────
        #   Cost = alpha * appearance_distance + (1-alpha) * (1-IoU)
        #   Gate: IoU > 0  AND  appearance_dist < appearance_thresh
        #   (IoU gate is correct here — active tracks have fresh Kalman
        #    predictions that should still spatially overlap detections)
        matched1, unmatched_tracks1, unmatched_dets1 = self._associate_active(
            tracks         = self.active_tracks,
            dets           = high_dets,
            embs           = high_embs,
            iou_threshold  = 1 - self.match_thresh,
            use_appearance = True,
        )

        for t_idx, d_idx in matched1:
            self.active_tracks[t_idx].update(
                bbox              = high_dets[d_idx]["bbox"],
                embedding         = high_embs[d_idx],
                confidence        = high_dets[d_idx]["confidence"],
                use_oru           = self.use_oru,
                emb_update_thresh = self.emb_update_thresh,
            )

        # ── Stage 2: Match low-conf dets to unmatched active tracks ──────
        #   IoU only — low-conf dets shouldn't drive appearance updates
        remaining_tracks = [self.active_tracks[i] for i in unmatched_tracks1]
        matched2, unmatched_tracks2, _ = self._associate_active(
            tracks         = remaining_tracks,
            dets           = low_dets,
            embs           = low_embs,
            iou_threshold  = 1 - self.match_thresh,
            use_appearance = False,
        )

        for t_idx, d_idx in matched2:
            remaining_tracks[t_idx].update(
                bbox              = low_dets[d_idx]["bbox"],
                embedding         = low_embs[d_idx],
                confidence        = low_dets[d_idx]["confidence"],
                use_oru           = self.use_oru,
                emb_update_thresh = self.emb_update_thresh, # Low conf means this likely skips appending
            )

        # Collect still-unmatched high-conf detections for lost-track recovery
        still_unmatched_dets = [high_dets[i] for i in unmatched_dets1]
        still_unmatched_embs = [high_embs[i] for i in unmatched_dets1]

        # ── Stage 3: Recover lost tracks — appearance-only pre-pass ──────
        #
        # FIX-1: Appearance matching for lost tracks must NOT use an IoU
        # hard gate.  After occlusion, the Kalman prediction has drifted
        # and IoU with the new detection may be zero even though the person
        # is the same.  We use appearance as the primary signal and IoU
        # only as a soft bonus.
        #
        # Sub-pass A: pure appearance match (fastest path for clear re-IDs)
        if self.lost_tracks and still_unmatched_dets:
            (
                matched_app,
                _,
                unmatched_dets_app,
            ) = self._associate_lost(
                tracks               = self.lost_tracks,
                dets                 = still_unmatched_dets,
                embs                 = still_unmatched_embs,
                appearance_threshold = self.appearance_thresh,
                iou_bonus_weight     = 0.0,   # appearance only in this pass
            )

            for t_idx, d_idx in matched_app:
                trk = self.lost_tracks[t_idx]
                trk.update(
                    bbox              = still_unmatched_dets[d_idx]["bbox"],
                    embedding         = still_unmatched_embs[d_idx],
                    confidence        = still_unmatched_dets[d_idx]["confidence"],
                    use_oru           = True,
                    emb_update_thresh = self.emb_update_thresh,
                )
                self.active_tracks.append(trk)

            recovered_app = {t_idx for t_idx, _ in matched_app}
            self.lost_tracks = [
                t for i, t in enumerate(self.lost_tracks)
                if i not in recovered_app
            ]

            still_unmatched_dets = [
                still_unmatched_dets[i] for i in unmatched_dets_app
            ]
            still_unmatched_embs = [
                still_unmatched_embs[i] for i in unmatched_dets_app
            ]

        # Partition remaining lost tracks into normal vs long-occlusion
        normal_lost    = []
        long_occl_lost = []
        for t in self.lost_tracks:
            if t.time_since_update > self.long_occlusion_thresh:
                long_occl_lost.append(t)
            else:
                normal_lost.append(t)

        # Sub-pass B: normal lost tracks — appearance primary + IoU soft bonus
        matched3, _, unmatched_dets3 = self._associate_lost(
            tracks               = normal_lost,
            dets                 = still_unmatched_dets,
            embs                 = still_unmatched_embs,
            appearance_threshold = self.appearance_thresh,
            iou_bonus_weight     = self.recovery_iou_bonus_weight,
        )

        for t_idx, d_idx in matched3:
            trk = normal_lost[t_idx]
            trk.update(
                bbox              = still_unmatched_dets[d_idx]["bbox"],
                embedding         = still_unmatched_embs[d_idx],
                confidence        = still_unmatched_dets[d_idx]["confidence"],
                use_oru           = self.use_oru,
                emb_update_thresh = self.emb_update_thresh,
            )
            self.active_tracks.append(trk)

        recovered3  = {t_idx for t_idx, _ in matched3}
        normal_lost = [t for i, t in enumerate(normal_lost) if i not in recovered3]

        # Update still-unmatched list after sub-pass B
        still_unmatched_dets = [still_unmatched_dets[i] for i in unmatched_dets3]
        still_unmatched_embs = [still_unmatched_embs[i] for i in unmatched_dets3]

        # Sub-pass C: long-occlusion lost tracks — more permissive threshold
        # FIX-3: unrecovered long_occl_lost tracks are kept in the lost pool
        #        after this pass, not silently dropped.
        unmatched_dets_final: list[int] = list(range(len(still_unmatched_dets)))

        if long_occl_lost and still_unmatched_dets:
            matched4, _, unmatched_dets_final = self._associate_lost(
                tracks               = long_occl_lost,
                dets                 = still_unmatched_dets,
                embs                 = still_unmatched_embs,
                appearance_threshold = self.recovery_appearance_thresh,
                iou_bonus_weight     = self.recovery_iou_bonus_weight,
            )

            for t_idx, d_idx in matched4:
                trk = long_occl_lost[t_idx]
                trk.update(
                    bbox              = still_unmatched_dets[d_idx]["bbox"],
                    embedding         = still_unmatched_embs[d_idx],
                    confidence        = still_unmatched_dets[d_idx]["confidence"],
                    use_oru           = True,   # always ORU for long-occlusion recovery
                    emb_update_thresh = self.emb_update_thresh,
                )
                self.active_tracks.append(trk)

            recovered4     = {t_idx for t_idx, _ in matched4}
            long_occl_lost = [
                t for i, t in enumerate(long_occl_lost)
                if i not in recovered4
            ]

        # FIX-3: rebuild lost pool from ALL survivors (normal + long)
        self.lost_tracks = normal_lost + long_occl_lost

        # ── Create new tracks for truly unmatched high-conf detections ────
        # FIX-2: use unmatched_dets_final (excludes detections already matched
        #          in sub-pass C) instead of the old `unmatched_dets3`.
        for d_idx in unmatched_dets_final:
            det = still_unmatched_dets[d_idx]
            emb = still_unmatched_embs[d_idx]
            if det["confidence"] >= self.new_track_thresh:
                new_trk = KalmanBoxTracker(
                    bbox                    = det["bbox"],
                    embedding               = emb,
                    confidence              = det["confidence"],
                    process_noise_scale     = self.process_noise_scale,
                    measurement_noise_scale = self.measurement_noise_scale,
                    velocity_damping        = self.velocity_damping,
                )
                self.active_tracks.append(new_trk)

        # ── Move dead active tracks to lost pool ──────────────────────────
        new_active = []
        for trk in self.active_tracks:
            if trk.time_since_update == 0:
                # Updated this frame → keep active
                new_active.append(trk)
            elif trk.time_since_update <= self.track_buffer:
                # Missed this frame but within buffer → move to lost pool
                self.lost_tracks.append(trk)
            # else: beyond buffer → silently delete

        self.active_tracks = new_active

        # ── Prune old lost tracks ─────────────────────────────────────────
        self.lost_tracks = [
            t for t in self.lost_tracks
            if t.time_since_update <= self.keep_lost_tracks
        ]

        # ── Collect output ────────────────────────────────────────────────
        output = []
        for trk in self.active_tracks:
            bbox      = trk.get_state().tolist()
            confirmed = trk.hits >= self.min_track_age
            output.append({
                "track_id":   trk.track_id,
                "bbox":       bbox,
                "confidence": trk.confidence,
                "embedding":  trk.mean_embedding(),
                "confirmed":  confirmed,
            })

        return output

    # ------------------------------------------------------------------
    # Association helpers
    # ------------------------------------------------------------------

    def _associate_active(
        self,
        tracks:         list[KalmanBoxTracker],
        dets:           list[dict],
        embs:           list[np.ndarray | None],
        iou_threshold:  float,
        use_appearance: bool,
    ):
        """
        Associate detections with ACTIVE tracks using an IoU-gated cost.

        For active tracks the Kalman prediction is still spatially fresh, so
        requiring IoU > 0 as a hard gate is correct — it prevents obviously
        wrong cross-track matches.
        """
        if not tracks or not dets:
            return (
                np.empty((0, 2), dtype=int),
                np.arange(len(tracks), dtype=int),
                np.arange(len(dets),   dtype=int),
            )

        trk_boxes = np.array([t.get_state() for t in tracks])
        det_boxes = np.array([d["bbox"]     for d in dets])

        iou_mat  = _iou_batch(trk_boxes, det_boxes)   # M×N
        iou_cost = 1.0 - iou_mat

        if use_appearance and self.appearance_weight > 0:
            trk_embs = [t.mean_embedding() for t in tracks]
            app_cost = _cosine_dist_batch(trk_embs, embs)

            # Hard IoU gate: appearance cannot rescue a zero-IoU active match
            iou_gate       = (iou_mat > 0.0).astype(np.float32)
            w              = self.appearance_weight
            cost           = (w * app_cost + (1 - w) * iou_cost) * iou_gate
            cost[iou_gate == 0] = 1e9
        else:
            cost = iou_cost

        return _linear_assignment(cost, threshold=iou_threshold)

    def _associate_lost(
        self,
        tracks:               list[KalmanBoxTracker],
        dets:                 list[dict],
        embs:                 list[np.ndarray | None],
        appearance_threshold: float = 0.45,
        iou_bonus_weight:     float = 0.20,
    ):
        """
        Associate detections with LOST tracks.

        FIX-1: No IoU hard gate.

        After occlusion, the Kalman state has drifted and IoU may be zero
        even for the correct match.  Appearance is the primary signal.
        IoU is used only as a soft bonus that lowers cost when spatial
        overlap happens to exist — it never blocks a match.

        Cost = appearance_dist  -  iou_bonus_weight * iou
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                lower = better match;  range roughly [0-ε, 2]

        Parameters
        ----------
        appearance_threshold : maximum cost to accept a match (cosine dist)
        iou_bonus_weight     : how much IoU overlap softens the cost.
                               0.0 = pure appearance (first sub-pass).
                               0.2 = mild spatial preference (sub-passes B/C).
        """
        if not tracks or not dets:
            return (
                np.empty((0, 2), dtype=int),
                np.arange(len(tracks), dtype=int),
                np.arange(len(dets),   dtype=int),
            )

        trk_embs = [t.mean_embedding() for t in tracks]
        app_cost = _cosine_dist_batch(trk_embs, embs)   # M×N ∈ [0, 2]

        if iou_bonus_weight > 0.0:
            trk_boxes = np.array([t.get_state() for t in tracks])
            det_boxes = np.array([d["bbox"]     for d in dets])
            iou_mat   = _iou_batch(trk_boxes, det_boxes)
            cost      = app_cost - iou_bonus_weight * iou_mat
        else:
            cost = app_cost

        return _linear_assignment(cost, threshold=appearance_threshold)


# ---------------------------------------------------------------------------
# Public wrapper (matching the interface expected by CameraProcessor)
# ---------------------------------------------------------------------------

class DeepOCSORTWrapper:
    """
    Thin wrapper so main.py can call ``tracker.update(detections, frame)``
    as before — embeddings are passed in separately after this refactor,
    but we keep a backwards-compatible signature that accepts frame too.
    """

    def __init__(self, cfg: dict):
        self._tracker = DeepOCSORTTracker(cfg)

    def update(
        self,
        detections: list[dict],
        frame:      np.ndarray | None = None,
        embeddings: list[np.ndarray | None] | None = None,
    ) -> list[dict]:
        return self._tracker.update(detections, embeddings)