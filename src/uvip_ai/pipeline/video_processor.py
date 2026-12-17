"""
Video Processing Pipeline untuk UVIP-AI.

Input: Video file (mp4, avi, mov)
Output: Video dengan segmentation overlay (color-coded classes)

Flow:
1. Extract frames dari video
2. Process setiap frame (segmentation)
3. Generate overlay visualization
4. Combine frames jadi video output
5. Save ke uploads/videos/ (flat) - hasil API video memakai
   `_encode_h264_frames` (ffmpeg) di main.py, bukan VideoWriter di sini.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Cityscapes color palette (19 classes)
CITYSCAPES_COLORS = {
    0: (128, 64, 128),    # road - purple
    1: (244, 35, 232),    # sidewalk - pink
    2: (70, 70, 70),      # building - gray
    3: (102, 102, 156),   # wall - dark blue
    4: (190, 153, 153),   # fence - light pink
    5: (153, 153, 153),   # pole - gray
    6: (250, 170, 30),    # traffic light - orange
    7: (220, 220, 0),     # traffic sign - yellow
    8: (107, 142, 35),    # vegetation - green
    9: (152, 251, 152),   # terrain - light green
    10: (70, 130, 180),   # sky - blue
    11: (220, 20, 60),    # person - red
    12: (255, 0, 0),      # rider - bright red
    13: (0, 0, 142),      # car - dark blue
    14: (0, 0, 70),       # truck - darker blue
    15: (0, 60, 100),     # bus - navy
    16: (0, 80, 100),     # train - teal
    17: (0, 0, 230),      # motorcycle - blue
    18: (119, 11, 32),    # bicycle - brown
}

# ─── Palet TAMPILAN overlay ──────────────────────────────────────────────
# Warna yang BENAR-BENAR dipakai untuk rendering overlay/seg (ganti
# CITYSCAPES_COLORS di atas yang warnanya tidak cocok dengan legend
# frontend). Nilai RGB — HARUS SAMA PERSIS dengan legend di
# flutter result_screen.dart & dashboard SegmentationResultView.tsx.
# Urutan sesuai legend: Vegetation, Sky, Vehicles, Building, Sidewalk, Road,
# lalu tambahan "Manusia" (bedakan dari building ungu & kendaraan merah) dan
# "Lainnya" (fence/pole/traffic light/sign).
DISPLAY_COLORS: dict[str, tuple[int, int, int]] = {
    "road":       (51, 65, 85),      # #334155
    "sidewalk":   (234, 179, 8),     # #eab308
    "building":   (139, 92, 246),    # #8b5cf6
    "vegetation": (34, 197, 94),     # #22c55e
    "sky":        (0, 180, 216),     # #00b4d8
    "vehicle":    (239, 68, 68),     # #ef4444
    "person":     (249, 115, 22),    # #f97316  manusia - jelas beda dari building & vehicle
    "other":      (148, 163, 184),   # #94a3b8  fence/pole/traffic light/sign
}

# id kelas Cityscapes (0..18) -> nama kelas tampilan di DISPLAY_COLORS.
CITYSCAPES_TO_DISPLAY: dict[int, str] = {
    0: "road", 1: "sidewalk", 2: "building", 3: "building",
    4: "other", 5: "other", 6: "other", 7: "other",
    8: "vegetation", 9: "vegetation", 10: "sky",
    11: "person", 12: "person",
    13: "vehicle", 14: "vehicle", 15: "vehicle",
    16: "vehicle", 17: "vehicle", 18: "vehicle",
}


def display_color_rgb(class_id: int) -> tuple[int, int, int]:
    """Warna RGB tampilan untuk satu id kelas Cityscapes."""
    return DISPLAY_COLORS[CITYSCAPES_TO_DISPLAY.get(int(class_id), "other")]


def display_color_bgr(class_id: int) -> tuple[int, int, int]:
    """Warna BGR (OpenCV) tampilan untuk satu id kelas Cityscapes."""
    r, g, b = display_color_rgb(class_id)
    return (b, g, r)


_ROTATE_CV2 = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def detect_video_rotation(video_path: Path, cap: Any = None) -> int:
    """Deteksi sudut rotasi searah jarum jam (0, 90, 180, 270) dari metadata video.

    Membaca `ffprobe` (`tags.rotate` / `side_data_list.rotation`) lebih dulu,
    lalu fallback ke `cv2.CAP_PROP_ORIENTATION_META` bila `ffprobe` tidak tersedia.
    """
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v", "quiet",
                    "-select_streams", "v:0",
                    "-show_entries", "stream_tags=rotate:stream_side_data=rotation",
                    "-of", "json",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                streams = data.get("streams") or []
                if streams:
                    stream = streams[0]
                    tag_rot = (stream.get("tags") or {}).get("rotate")
                    if tag_rot is not None:
                        deg = int(round(float(tag_rot))) % 360
                        if deg in _ROTATE_CV2:
                            return deg
                    for sd in stream.get("side_data_list") or []:
                        if "rotation" in sd:
                            # Display Matrix FFmpeg bertanda negatif untuk rotasi searah jarum jam.
                            deg = (-int(round(float(sd["rotation"])))) % 360
                            if deg in _ROTATE_CV2:
                                return deg
        except Exception as exc:
            logger.debug("ffprobe orientation check failed for %s: %s", video_path, exc)

    if cap is not None and hasattr(cv2, "CAP_PROP_ORIENTATION_META"):
        try:
            deg = int(round(float(cap.get(cv2.CAP_PROP_ORIENTATION_META)))) % 360
            if deg in _ROTATE_CV2:
                return deg
        except Exception:
            pass
    return 0


def prepare_upright_capture(video_path: Path, cap: Any) -> int:
    """Siapkan VideoCapture agar orientasi frame deterministik dan kembalikan rotasi manual."""
    auto_prop = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if auto_prop is not None:
        disabled = cap.set(auto_prop, 0)
        if not disabled and cap.get(auto_prop) == 1:
            return 0
    return detect_video_rotation(video_path, cap)


def apply_rotation(frame: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Putar frame agar tegak sesuai sudut searah jarum jam (0, 90, 180, 270)."""
    code = _ROTATE_CV2.get(rotation_deg)
    return cv2.rotate(frame, code) if code is not None else frame


class VideoProcessor:
    """Process video frames dengan segmentation overlay."""

    def __init__(self, output_dir: str = "uploads/videos"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_frames_dir = self.output_dir / "temp_frames"

    def extract_frames(self, video_path: str, fps: float = None) -> list[Path]:
        """Extract frames dari video. Jika fps=None, extract semua frame."""
        self.temp_frames_dir.mkdir(parents=True, exist_ok=True)
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        rotation_deg = prepare_upright_capture(video_path, cap)
        frame_paths = []
        frame_idx = 0
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        target_fps = fps if fps else original_fps

        # Calculate frame skip ratio
        skip_ratio = max(1, int(original_fps / target_fps)) if target_fps > 0 else 1

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = apply_rotation(frame, rotation_deg)

                if frame_idx % skip_ratio == 0:
                    frame_path = self.temp_frames_dir / f"frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(frame_path), frame)
                    frame_paths.append(frame_path)

                frame_idx += 1
        finally:
            cap.release()

        logger.info(f"Extracted {len(frame_paths)} frames from {video_path.name}")
        return frame_paths

    def create_overlay(self, frame: np.ndarray, segmentation_mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """Create color overlay dari segmentation mask.

        Warna = palet TAMPILAN (DISPLAY_COLORS), BGR (OpenCV), sama dengan
        legend frontend. Frame diasumsikan BGR (hasil cv2.imread).
        """
        overlay = frame.copy()

        # Apply color untuk setiap class
        for class_id in CITYSCAPES_TO_DISPLAY:
            mask = segmentation_mask == class_id
            if np.any(mask):
                overlay[mask] = display_color_bgr(class_id)

        # Blend dengan original
        result = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)
        return result

    def combine_frames_to_video(
        self,
        frame_paths: list[Path],
        output_path: str,
        fps: float = 30.0,
        codec: str = "avc1"
    ) -> Path:
        """Combine frames jadi video lewat OpenCV VideoWriter.

        PERINGATAN: default-nya H.264 (avc1), BUKAN mp4v. mp4v menghasilkan
        MPEG-4 Part 2 yang bisa dibuka OpenCV tapi DITOLAK Chrome/Firefox
        <video> (MEDIA_ERR_SRC_NOT_SUPPORTED) — itu penyebab video "sukses"
        tapi tidak bisa diputar di web. Untuk jalur produksi API video,
        pakai `_encode_h264_frames` (ffmpeg) yang juga memverifikasi codec;
        helper ini hanya untuk pemakaian lokal/eksperimen.
        """
        if not frame_paths:
            raise ValueError("No frames to combine")

        # Read first frame untuk get dimensions
        first_frame = cv2.imread(str(frame_paths[0]))
        if first_frame is None:
            raise ValueError(f"Cannot read frame: {frame_paths[0]}")

        height, width = first_frame.shape[:2]
        output_path = Path(output_path)

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        try:
            for frame_path in frame_paths:
                frame = cv2.imread(str(frame_path))
                if frame is not None:
                    out.write(frame)
        finally:
            out.release()

        # VideoWriter gagal menulis TANPA exception (file 0-byte) kalau encoder
        # codec tidak tersedia di OpenCV build ini. Jangan diamkan.
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(
                f"VideoWriter gagal menulis {output_path.name} (codec={codec}). "
                "Pakai jalur ffmpeg H.264 (`_encode_h264_frames` di API).")

        logger.info(f"Created video: {output_path} ({len(frame_paths)} frames @ {fps} fps)")
        return output_path

    def cleanup_temp_frames(self):
        """Cleanup temporary frames."""
        if self.temp_frames_dir.exists():
            shutil.rmtree(self.temp_frames_dir)
            self.temp_frames_dir.mkdir(parents=True, exist_ok=True)

    def get_video_info(self, video_path: str) -> dict[str, Any]:
        """Get video metadata."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0

            return {
                "fps": fps,
                "frame_count": frame_count,
                "width": width,
                "height": height,
                "duration_seconds": duration,
            }
        finally:
            cap.release()

    def process_video(
        self,
        video_path: str,
        segmentation_model,
        output_fps: float = None,
        overlay_alpha: float = 0.5
    ) -> dict[str, Any]:
        """
        Process video dengan segmentation overlay.

        Args:
            video_path: Path ke video input
            segmentation_model: Instance SegformerB5
            output_fps: FPS output (default: sama dengan input)
            overlay_alpha: Transparency overlay (0.0-1.0)

        Returns:
            dict dengan video_url, video_info, dan aggregated metrics
        """
        import time
        start_time = time.time()

        video_path = Path(video_path)
        video_info = self.get_video_info(str(video_path))

        # Extract frames
        logger.info(f"Processing video: {video_path.name}")
        frame_paths = self.extract_frames(str(video_path), fps=output_fps)

        if not frame_paths:
            raise ValueError("No frames extracted from video")

        # Process each frame
        processed_frames = []
        all_metrics = []

        for i, frame_path in enumerate(frame_paths):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue

            # Run segmentation
            seg_result = segmentation_model.infer(frame)
            seg_map = seg_result["seg_map"]
            metrics = seg_result["metrics"]
            all_metrics.append(metrics)

            # Create overlay
            overlay_frame = self.create_overlay(frame, seg_map, alpha=overlay_alpha)

            # Save processed frame
            processed_path = self.temp_frames_dir / f"processed_{i:06d}.jpg"
            cv2.imwrite(str(processed_path), overlay_frame)
            processed_frames.append(processed_path)

            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(frame_paths)} frames")

        # Combine into video
        output_video_name = f"segmented_{video_path.stem}_{int(time.time())}.mp4"
        output_video_path = self.output_dir / output_video_name

        final_fps = output_fps if output_fps else video_info["fps"]
        self.combine_frames_to_video(processed_frames, str(output_video_path), fps=final_fps)

        # Cleanup temp frames
        self.cleanup_temp_frames()

        # Aggregate metrics (average across all frames)
        avg_metrics = {}
        if all_metrics:
            for key in all_metrics[0].keys():
                values = [m[key] for m in all_metrics if key in m]
                avg_metrics[key] = float(np.mean(values)) if values else 0.0

        elapsed = time.time() - start_time
        logger.info(f"Video processing completed in {elapsed:.2f}s")

        return {
            "video_url": str(output_video_path),
            "video_info": video_info,
            "segmentation_results": avg_metrics,
            "frames_processed": len(processed_frames),
            "processing_time_seconds": elapsed,
        }
