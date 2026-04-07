"""
Multi-Camera Multi-Person Tracking System
==========================================
Tracks persons across multiple cameras with consistent global IDs.
No pre-built view map required — identity matching is done purely
via appearance embeddings + temporal constraints.

Author : Production-grade CV pipeline
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from detectors.yolo_detector import YOLODetector
from trackers.deep_ocsort import DeepOCSORTWrapper
from reid.osnet_reid import OSNetReID
from matching.global_id_manager import GlobalIDManager
from utils.visualizer import Visualizer
from utils.video_writer import VideoWriter
from utils.logger import setup_logger

logger = setup_logger(__name__)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def open_source(src: str) -> cv2.VideoCapture:
    """Open a video file or RTSP/HTTP stream."""
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {src}")
    return cap


def get_video_props(cap: cv2.VideoCapture):
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    return w, h, fps


def resize_to_fit(frame: np.ndarray, max_width: int | None, max_height: int | None) -> np.ndarray:
    """
    Shrink a frame to fit inside the configured preview bounds.
    Tracking still runs on the original frames; only the displayed preview changes.
    """
    if not max_width and not max_height:
        return frame

    h, w = frame.shape[:2]
    width_scale = (max_width / w) if max_width else 1.0
    height_scale = (max_height / h) if max_height else 1.0
    scale = min(width_scale, height_scale, 1.0)

    if scale >= 1.0:
        return frame

    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


class CameraProcessor:
    """
    Per-camera pipeline: detection → tracking → ReID embedding extraction.
    Produces tracklets with appearance embeddings ready for cross-camera matching.
    """

    def __init__(self, cam_id: int, cfg: dict, detector: YOLODetector, reid: OSNetReID):
        self.cam_id = cam_id
        self.cfg = cfg
        self.detector = detector
        self.reid = reid
        self.tracker = DeepOCSORTWrapper(cfg["tracker"])

    def process_frame(self, frame: np.ndarray) -> list:
        """
        Run detection + tracking + ReID on a single frame.
        Returns list of dicts: {track_id, bbox, embedding, cam_id}
        """
        detections = self.detector.detect(frame)
        
        det_embeddings = []
        for det in detections:
            bbox = np.array(det["bbox"]).flatten()
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            w, h = x2 - x1, y2 - y1
            if w > 20 and h > 20:
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    emb = self.reid.extract(crop)
                else:
                    emb = None
            else:
                emb = None
            det_embeddings.append(emb)
        
        tracks = self.tracker.update(detections, embeddings=det_embeddings)

        results = []
        for trk in tracks:
            bbox = np.array(trk["bbox"]).flatten()
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            w, h = x2 - x1, y2 - y1
            if w < 10 or h < 10:
                continue

            embedding = trk.get("embedding")
            if embedding is None and w > 20 and h > 20:
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    embedding = self.reid.extract(crop)

            if embedding is not None:
                results.append(
                    {
                        "cam_id": self.cam_id,
                        "track_id": trk["track_id"],
                        "bbox": (x1, y1, x2, y2),
                        "embedding": embedding,
                        "confidence": trk.get("confidence", 1.0),
                    }
                )
        return results


def run(args, cfg):
    logger.info("Initializing pipeline...")

    # ── Shared models (loaded once, used by both cameras) ──
    detector = YOLODetector(cfg["detector"])
    reid_model = OSNetReID(cfg["reid"])
    global_id_mgr = GlobalIDManager(cfg["matching"])

    # ── Per-camera processors ──
    cam0 = CameraProcessor(0, cfg, detector, reid_model)
    cam1 = CameraProcessor(1, cfg, detector, reid_model)

    # ── Video sources ──
    cap0 = open_source(args.source1)
    cap1 = open_source(args.source2)

    w0, h0, fps0 = get_video_props(cap0)
    w1, h1, fps1 = get_video_props(cap1)
    fps = max(fps0, fps1)

    logger.info(f"Camera 0 → {w0}x{h0} @ {fps0:.1f}fps")
    logger.info(f"Camera 1 → {w1}x{h1} @ {fps1:.1f}fps")

    # ── Output writers ──
    out_dir = Path(cfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    combined_w = w0 + w1
    combined_h = max(h0, h1)    

    visualizer = Visualizer(cfg.get("visualization", {}))
    display_cfg = cfg.get("display", {})
    display_max_width = display_cfg.get("max_width", 1280)
    display_max_height = display_cfg.get("max_height", 720)
    window_name = "Multi-Camera Tracking"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    combined = np.zeros((combined_h, combined_w, 3), dtype=np.uint8)

    frame_idx = 0
    t_start = time.time()

    logger.info("Starting processing loop. Press Ctrl+C to stop.")

    try:
        while True:
            ret0, frame0 = cap0.read()
            ret1, frame1 = cap1.read()

            if not ret0 and not ret1:
                logger.info("Both streams exhausted. Done.")
                break

            # Use blank frames if one stream ends before the other
            if not ret0:
                frame0 = np.zeros((h0, w0, 3), dtype=np.uint8)
            if not ret1:
                frame1 = np.zeros((h1, w1, 3), dtype=np.uint8)

            # ── Per-camera processing ──
            tracks0 = cam0.process_frame(frame0)
            tracks1 = cam1.process_frame(frame1)

            # ── Cross-camera ID assignment ──
            timestamp = frame_idx / fps
            global_id_mgr.update(tracks0 + tracks1, timestamp)

            # ── Annotate frames ──
            vis0 = visualizer.draw(frame0.copy(), tracks0, global_id_mgr, cam_id=0)
            vis1 = visualizer.draw(frame1.copy(), tracks1, global_id_mgr, cam_id=1)

            combined.fill(0)
            combined[:h0, :w0] = vis0
            combined[:h1, w0:w0 + w1] = vis1
            preview = resize_to_fit(combined, display_max_width, display_max_height)
            cv2.imshow(window_name, preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            
            del vis0, vis1

            frame_idx += 1

            if frame_idx % 100 == 0:
                elapsed = time.time() - t_start
                fps_actual = frame_idx / elapsed
                logger.info(
                    f"Frame {frame_idx} | {fps_actual:.1f} fps | "
                    f"Active global IDs: {global_id_mgr.num_active()}"
                )

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()

        elapsed = time.time() - t_start
        logger.info(
            f"Finished. {frame_idx} frames in {elapsed:.1f}s "
            f"({frame_idx/max(elapsed,1):.1f} fps avg)"
        )
        logger.info(f"Outputs saved to: {out_dir.resolve()}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-Camera Multi-Person Tracker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --source1 video1.mp4 --source2 video2.mp4
  python main.py --source1 rtsp://cam1/stream --source2 rtsp://cam2/stream
  python main.py --source1 video1.mp4 --source2 video2.mp4 --config custom.yaml
        """,
    )
    p.add_argument("--source1", required=True, help="Path or URL to camera 1")
    p.add_argument("--source2", required=True, help="Path or URL to camera 2")
    p.add_argument("--config", default="config.yaml", help="Config file path")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    run(args, cfg)
