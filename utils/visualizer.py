"""
utils/visualizer.py
====================
Draw tracking results on frames.

Color assignment: deterministic per global ID using a seeded palette so
colors are consistent across frames and runs.
"""

import colorsys
import logging
from typing import Dict, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _generate_palette(n: int = 1024, seed: int = 42) -> List[tuple]:
    """
    Generate N visually distinct BGR colors using HSV space.
    Seeded so the same global ID always gets the same color.
    """
    rng = np.random.default_rng(seed)
    palette = []
    for _ in range(n):
        h = rng.uniform(0.0, 1.0)
        s = rng.uniform(0.5, 1.0)
        v = rng.uniform(0.7, 1.0)
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        palette.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR
    return palette


class Visualizer:

    _PALETTE = _generate_palette(1024, seed=42)

    def __init__(self, cfg: dict):
        self.thickness = cfg.get("box_thickness", 2)
        self.font_scale = cfg.get("font_scale", 0.6)
        self.show_confidence = cfg.get("show_confidence", True)
        self.show_cam_id = cfg.get("show_cam_id", True)

    def _color(self, global_id: int) -> tuple:
        return self._PALETTE[global_id % len(self._PALETTE)]

    def draw(self, frame: np.ndarray, tracks: List[Dict], global_id_mgr, cam_id: int) -> np.ndarray:
        """
        Annotate frame with bounding boxes and global IDs.

        tracks: list of {cam_id, track_id, bbox, confidence, embedding}
        """
        for trk in tracks:
            gid = global_id_mgr.get_global_id(cam_id, trk["track_id"])
            if gid is None:
                # Track has no global ID yet
                color = (120, 120, 120)
                label = f"L:{trk['track_id']}  G:?"
            else:
                color = self._color(gid)
                label = f"L:{trk['track_id']}  G:{gid}"
                if self.show_confidence:
                    label += f"  {trk['confidence']:.2f}"

            x1, y1, x2, y2 = [int(v) for v in trk["bbox"]]

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)

            # Label background
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
            )
            label_y = max(y1 - 5, th + 5)
            cv2.rectangle(
                frame,
                (x1, label_y - th - 5),
                (x1 + tw + 4, label_y + 3),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 2, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Camera label in top-left corner
        if self.show_cam_id:
            cam_label = f"CAM {cam_id}"
            cv2.putText(
                frame,
                cam_label,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            # Active global IDs count
            active_label = f"Active IDs: {global_id_mgr.num_active()}"
            cv2.putText(
                frame,
                active_label,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        return frame
