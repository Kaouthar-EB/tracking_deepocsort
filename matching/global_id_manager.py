import logging
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_GLOBAL_ID_COUNTER = 0


def _next_global_id() -> int:
    global _GLOBAL_ID_COUNTER
    _GLOBAL_ID_COUNTER += 1
    return _GLOBAL_ID_COUNTER


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class GlobalIdentity:
    def __init__(self, global_id: int, embedding: np.ndarray, timestamp: float):
        self.global_id = global_id
        self.gallery: deque = deque()
        self.gallery.append((timestamp, embedding.copy()))
        self.last_seen: Dict[int, float] = {}
        self.local_track_map: Dict[Tuple[int, int], float] = {}
        self.created_at = timestamp
        self._mean_embedding: Optional[np.ndarray] = embedding.copy()

    def update(self, embedding, cam_id, local_id, timestamp, window_secs, ema_alpha, max_embeddings):
        self.gallery.append((timestamp, embedding.copy()))
        self.last_seen[cam_id] = timestamp
        self.local_track_map[(cam_id, local_id)] = timestamp

        cutoff = timestamp - window_secs
        while self.gallery and self.gallery[0][0] < cutoff:
            self.gallery.popleft()
        while len(self.gallery) > max_embeddings:
            self.gallery.popleft()

        if self._mean_embedding is None:
            self._mean_embedding = embedding.copy()
        else:
            norm = np.linalg.norm(self._mean_embedding)
            self._mean_embedding = ema_alpha * embedding + (1.0 - ema_alpha) * self._mean_embedding
            if norm > 1e-8:
                new_norm = np.linalg.norm(self._mean_embedding)
                if new_norm > 1e-8:
                    self._mean_embedding /= new_norm

    def gallery_max_similarity(self, query: np.ndarray, window_secs: float, now: float) -> float:
        # Use ALL gallery embeddings, not just recent window (critical for occlusion recovery)
        best = 0.0
        for ts, emb in self.gallery:
            sim = cosine_similarity(query, emb)
            if sim > best:
                best = sim
        
        # Also compare against the EMA mean embedding (captures overall appearance)
        if self._mean_embedding is not None:
            sim = cosine_similarity(query, self._mean_embedding)
            if sim > best:
                best = sim
                
        return best

    def last_seen_any(self) -> float:
        if not self.last_seen:
            return 0.0
        return max(self.last_seen.values())


class GlobalIDManager:
    def __init__(self, cfg: dict):
        self.sim_threshold    = cfg.get("similarity_threshold", 0.70)
        self.max_time_gap     = cfg.get("max_time_gap", 30.0)
        self.embedding_window = cfg.get("embedding_window", 8.0)
        self.min_track_age    = cfg.get("min_track_age", 3)
        self.global_id_ttl    = cfg.get("global_id_ttl", 90.0)
        self.ema_alpha        = cfg.get("ema_alpha", 0.95)
        self.max_embeddings   = cfg.get("max_embeddings_per_id", 50)
        
        # Long occlusion recovery parameters
        self.recovery_threshold    = cfg.get("recovery_threshold", 0.55)
        self.recovery_max_time_gap = cfg.get("recovery_max_time_gap", 90.0)
        
        # Stronger occlusion handling
        self.strong_recovery_threshold = cfg.get("strong_recovery_threshold", 0.45)
        self.strong_recovery_max_gap = cfg.get("strong_recovery_max_gap", 180.0)
        self.min_gallery_for_recovery = cfg.get("min_gallery_for_recovery", 3)

        self.identities: Dict[int, GlobalIdentity] = {}
        self.local_to_global: Dict[Tuple[int, int], int] = {}
        self._track_ages: Dict[Tuple[int, int], int] = defaultdict(int)

    def update(self, all_tracks: List[Dict], timestamp: float):
        current_keys = {(t["cam_id"], t["track_id"]) for t in all_tracks}

        for key in list(self._track_ages.keys()):
            if key not in current_keys:
                del self._track_ages[key]

        for trk in all_tracks:
            key = (trk["cam_id"], trk["track_id"])
            if key not in self._track_ages:
                self._track_ages[key] = 0
            self._track_ages[key] += 1

        self._prune_expired(timestamp)

        for trk in all_tracks:
            cam_id    = trk["cam_id"]
            local_id  = trk["track_id"]
            embedding = trk["embedding"]
            key       = (cam_id, local_id)

            # Skip if embedding is too weak
            if embedding is None or np.linalg.norm(embedding) < 0.1:
                continue

            if key in self.local_to_global:
                gid = self.local_to_global[key]
                if gid in self.identities:
                    self.identities[gid].update(
                        embedding, cam_id, local_id, timestamp,
                        self.embedding_window, self.ema_alpha, self.max_embeddings,
                    )
                else:
                    self.local_to_global.pop(key, None)
                    gid = self._match(embedding, cam_id, timestamp)
                    if gid is None:
                        gid = _next_global_id()
                        self.identities[gid] = GlobalIdentity(gid, embedding, timestamp)
                        logger.debug(f"New global ID {gid} → cam{cam_id} local{local_id}")
                    self.local_to_global[key] = gid
                    self.identities[gid].update(
                        embedding, cam_id, local_id, timestamp,
                        self.embedding_window, self.ema_alpha, self.max_embeddings,
                    )
            else:
                # First time seeing this local track - try to match to existing global ID
                # This is critical for occlusion recovery
                gid = self._match(embedding, cam_id, timestamp)
                if gid is None:
                    gid = _next_global_id()
                    self.identities[gid] = GlobalIdentity(gid, embedding, timestamp)
                    logger.debug(f"New global ID {gid} → cam{cam_id} local{local_id}")

                self.local_to_global[key] = gid
                self.identities[gid].update(
                    embedding, cam_id, local_id, timestamp,
                    self.embedding_window, self.ema_alpha, self.max_embeddings,
                )

    def get_global_id(self, cam_id: int, local_id: int) -> Optional[int]:
        return self.local_to_global.get((cam_id, local_id))

    def num_active(self) -> int:
        return len(self.identities)

    def _match(self, query: np.ndarray, cam_id: int, timestamp: float) -> Optional[int]:
        best_gid = None
        best_sim = self.sim_threshold  # must beat this to match
        
        # Use more permissive thresholds for long-occlusion recovery
        for gid, identity in self.identities.items():
            time_since_last = timestamp - identity.last_seen_any()
            
            # Determine effective thresholds based on time since last seen
            if time_since_last > 120.0 and len(identity.gallery) >= self.min_gallery_for_recovery:
                # Very long occlusion: use strongest recovery mode
                effective_threshold = self.strong_recovery_threshold
                effective_max_time_gap = self.strong_recovery_max_gap
            elif time_since_last > 30.0:
                # Long occlusion recovery mode
                effective_threshold = self.recovery_threshold
                effective_max_time_gap = self.recovery_max_time_gap
            else:
                effective_threshold = self.sim_threshold
                effective_max_time_gap = self.max_time_gap
            
            # Temporal gate
            if time_since_last > effective_max_time_gap:
                continue

            # If this identity was seen on the SAME camera very recently,
            # it's almost certainly a different person still in frame — skip.
            if cam_id in identity.last_seen:
                time_since_cam = timestamp - identity.last_seen[cam_id]
                if time_since_cam < 1.0:
                    continue

            # Use ALL gallery embeddings (not just recent window) for matching
            sim = identity.gallery_max_similarity(query, 0, timestamp)
            
            # DEBUG: log all matching attempts
            logger.debug(f"  GID {gid}: sim={sim:.3f} (t={time_since_last:.1f}s, thr={effective_threshold:.2f})")
            
            if sim > effective_threshold and sim > best_sim:
                best_sim = sim
                best_gid = gid

        if best_gid:
            logger.debug(f"MATCHED: best GID={best_gid} sim={best_sim:.3f}")
        else:
            logger.debug(f"NO MATCH: no similarity above threshold")
            
        return best_gid

    def _prune_expired(self, timestamp: float):
        expired = [
            gid for gid, identity in self.identities.items()
            if timestamp - identity.last_seen_any() > self.global_id_ttl
        ]
        for gid in expired:
            del self.identities[gid]
        stale = [k for k, v in self.local_to_global.items() if v in set(expired)]
        for k in stale:
            del self.local_to_global[k]