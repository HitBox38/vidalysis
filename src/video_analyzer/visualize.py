"""
Visualization module for video analysis.

Provides functionality to draw bounding boxes, labels, and annotations
on frames, and to create annotated preview videos.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from video_analyzer.analyze import FrameAnalysis, Detection, OCRResult
from video_analyzer.extract import ExtractedFrame
from video_analyzer.utils import (
    get_logger,
    ensure_output_dir,
    create_progress_bar,
    seconds_to_timestamp,
    format_confidence,
)


# Color palette for different object categories (BGR format)
COLORS = {
    "person": (66, 133, 244),    # Google Blue
    "car": (52, 168, 83),        # Google Green
    "truck": (52, 168, 83),
    "bicycle": (251, 188, 5),    # Google Yellow
    "motorcycle": (251, 188, 5),
    "dog": (234, 67, 53),        # Google Red
    "cat": (234, 67, 53),
    "bird": (154, 103, 223),     # Purple
    "default": (180, 180, 180),  # Gray
}

# OCR text color
OCR_COLOR = (0, 200, 255)  # Orange


@dataclass
class VisualizationConfig:
    """Configuration for visualization."""

    draw_boxes: bool = True
    draw_labels: bool = True
    draw_confidence: bool = True
    draw_timestamp: bool = True
    draw_ocr: bool = True
    box_thickness: int = 2
    font_scale: float = 0.6
    font_thickness: int = 2
    label_background: bool = True
    output_quality: int = 95  # JPEG quality


class FrameVisualizer:
    """
    Draws annotations on video frames and creates preview videos.
    """

    def __init__(self, config: Optional[VisualizationConfig] = None):
        """
        Initialize frame visualizer.

        Args:
            config: Visualization configuration
        """
        self.config = config or VisualizationConfig()
        self.logger = get_logger()

    def get_color(self, label: str) -> Tuple[int, int, int]:
        """Get color for an object label."""
        label_lower = label.lower()
        for key, color in COLORS.items():
            if key in label_lower:
                return color
        return COLORS["default"]

    def annotate_frame(
        self,
        frame: np.ndarray,
        analysis: FrameAnalysis,
        show_timestamp: bool = True,
    ) -> np.ndarray:
        """
        Annotate a frame with detection results.

        Args:
            frame: BGR image array
            analysis: FrameAnalysis with detection results
            show_timestamp: Whether to show timestamp overlay

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        if self.config.draw_boxes:
            for det in analysis.detections:
                self._draw_detection(annotated, det)

        if self.config.draw_ocr:
            for ocr in analysis.ocr_results:
                self._draw_ocr(annotated, ocr)

        if show_timestamp and self.config.draw_timestamp:
            self._draw_timestamp(annotated, seconds_to_timestamp(analysis.timestamp_s))

        if analysis.scene:
            self._draw_scene_label(annotated, f"Scene: {analysis.scene.label} ({format_confidence(analysis.scene.confidence)})")

        if analysis.motion_score is not None:
            self._draw_motion_indicator(annotated, analysis.motion_score)

        return annotated

    def _draw_detection(
        self,
        frame: np.ndarray,
        detection: Detection,
    ) -> None:
        """Draw a single detection on frame."""
        x, y, w, h = [int(v) for v in detection.bbox]
        color = self.get_color(detection.label)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, self.config.box_thickness)

        if self.config.draw_labels:
            label_text = f"{detection.label} {format_confidence(detection.confidence)}" if self.config.draw_confidence else detection.label
            (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale, self.config.font_thickness)

            if self.config.label_background:
                cv2.rectangle(frame, (x, y - text_h - baseline - 5), (x + text_w + 5, y), color, -1)
                text_color = (255, 255, 255)
            else:
                text_color = color

            cv2.putText(
                frame,
                label_text,
                (x + 2, y - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.font_scale,
                text_color,
                self.config.font_thickness,
            )

    def _draw_ocr(self, frame: np.ndarray, ocr_result: OCRResult) -> None:
        """Draw OCR result on frame."""
        x, y, w, h = [int(v) for v in ocr_result.bbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), OCR_COLOR, 1)

        label = f'"{ocr_result.text}"'
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale * 0.8, 1)
        cv2.rectangle(
            frame,
            (x, y - text_h - baseline - 3),
            (x + text_w + 4, y),
            OCR_COLOR,
            -1,
        )
        cv2.putText(frame, label, (x + 2, y - baseline - 1), cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale * 0.8, (0, 0, 0), 1)

    def _draw_timestamp(self, frame: np.ndarray, timestamp: str) -> None:
        """Draw timestamp in bottom-left corner."""
        h, w = frame.shape[:2]
        (text_w, text_h), baseline = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale, self.config.font_thickness)
        margin = 10
        x, y = margin, h - margin
        cv2.rectangle(frame, (x - 2, y - text_h - baseline), (x + text_w + 4, y + 5), (0, 0, 0), -1)
        cv2.putText(frame, timestamp, (x, y - baseline), cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale, (255, 255, 255), self.config.font_thickness)

    def _draw_scene_label(self, frame: np.ndarray, scene_text: str) -> None:
        """Draw scene classification in top-left corner."""
        (text_w, text_h), baseline = cv2.getTextSize(scene_text, cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale * 0.8, 1)
        margin = 10
        cv2.rectangle(frame, (margin - 2, margin), (margin + text_w + 4, margin + text_h + baseline + 4), (0, 0, 0), -1)
        cv2.putText(frame, scene_text, (margin, margin + text_h + 2), cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale * 0.8, (200, 200, 200), 1)

    def _draw_motion_indicator(self, frame: np.ndarray, motion_score: float) -> None:
        """Draw motion indicator bar on right side."""
        h, w = frame.shape[:2]
        bar_width, bar_height = 20, 100
        bar_x, bar_y = w - bar_width - 10, h - bar_height - 10

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)

        level = min(motion_score / 10.0, 1.0)
        fill_height = int(bar_height * level)
        color = (0, 200, 0) if level < 0.3 else (0, 200, 255) if level < 0.6 else (0, 0, 255)

        if fill_height > 0:
            cv2.rectangle(frame, (bar_x, bar_y + bar_height - fill_height), (bar_x + bar_width, bar_y + bar_height), color, -1)

        cv2.putText(frame, "M", (bar_x + 5, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def save_annotated_frames(
        self,
        frames: list[ExtractedFrame],
        analyses: list[FrameAnalysis],
        output_dir: Path,
        show_progress: bool = True,
    ) -> list[Path]:
        """
        Save annotated frames to disk.

        Args:
            frames: List of ExtractedFrame objects
            analyses: List of corresponding FrameAnalysis objects
            output_dir: Output directory for annotated frames
            show_progress: Whether to show progress bar

        Returns:
            List of saved file paths
        """
        output_dir = ensure_output_dir(output_dir)
        saved_paths = []
        analysis_lookup = {a.frame_index: a for a in analyses}

        progress = create_progress_bar() if show_progress else None
        task = None
        if progress:
            progress.start()
            task = progress.add_task("Saving annotated frames...", total=len(frames))

        try:
            for frame in frames:
                analysis = analysis_lookup.get(frame.frame_index)
                if analysis:
                    annotated = self.annotate_frame(frame.frame, analysis)
                else:
                    annotated = frame.frame

                filename = f"annotated_{frame.frame_index:06d}.jpg"
                output_path = output_dir / filename

                cv2.imwrite(
                    str(output_path),
                    annotated,
                    [cv2.IMWRITE_JPEG_QUALITY, self.config.output_quality],
                )
                saved_paths.append(output_path)

                if progress and task is not None:
                    progress.update(task, advance=1)

        finally:
            if progress:
                progress.stop()

        self.logger.info(f"Saved {len(saved_paths)} annotated frames to {output_dir}")
        return saved_paths

    def create_preview_video(
        self,
        frames: list[ExtractedFrame],
        analyses: list[FrameAnalysis],
        output_path: Path,
        fps: float = 2.0,
        show_progress: bool = True,
    ) -> Path:
        """
        Create an annotated preview video.

        Args:
            frames: List of ExtractedFrame objects
            analyses: List of corresponding FrameAnalysis objects
            output_path: Output video file path
            fps: Output video frame rate
            show_progress: Whether to show progress bar

        Returns:
            Path to created video
        """
        if not frames:
            raise ValueError("No frames provided for preview video")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        height, width = frames[0].frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create video writer for {output_path}")

        analysis_lookup = {a.frame_index: a for a in analyses}

        progress = create_progress_bar() if show_progress else None
        task = None
        if progress:
            progress.start()
            task = progress.add_task("Creating preview video...", total=len(frames))

        try:
            for frame in frames:
                analysis = analysis_lookup.get(frame.frame_index)
                if analysis:
                    annotated = self.annotate_frame(frame.frame, analysis)
                else:
                    annotated = frame.frame

                writer.write(annotated)

                if progress and task is not None:
                    progress.update(task, advance=1)

        finally:
            writer.release()
            if progress:
                progress.stop()

        self.logger.info(f"Created preview video: {output_path}")
        return output_path


class ThumbnailGenerator:
    """Generate thumbnail images from video analysis."""

    def __init__(self, size: Tuple[int, int] = (320, 180)):
        """
        Initialize thumbnail generator.

        Args:
            size: Thumbnail size (width, height)
        """
        self.size = size
        self.logger = get_logger()

    def generate_thumbnail(
        self,
        frame: np.ndarray,
        analysis: Optional[FrameAnalysis] = None,
    ) -> np.ndarray:
        """
        Generate a thumbnail from a frame.

        Args:
            frame: BGR image array
            analysis: Optional FrameAnalysis for annotations

        Returns:
            Thumbnail image
        """
        thumbnail = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)

        if analysis and analysis.detections:
            h_scale, w_scale = self.size[1] / frame.shape[0], self.size[0] / frame.shape[1]
            for det in analysis.detections[:3]:
                x, y, w, h = det.bbox
                x, y, w, h = int(x * w_scale), int(y * h_scale), int(w * w_scale), int(h * h_scale)
                cv2.rectangle(thumbnail, (x, y), (x + w, y + h), (66, 133, 244), 1)

        return thumbnail

    def create_contact_sheet(
        self,
        frames: list[ExtractedFrame],
        analyses: list[FrameAnalysis],
        cols: int = 4,
        output_path: Optional[Path] = None,
    ) -> np.ndarray:
        """
        Create a contact sheet (grid of thumbnails) from frames.

        Args:
            frames: List of ExtractedFrame objects
            analyses: List of FrameAnalysis objects
            cols: Number of columns in grid
            output_path: Optional path to save image

        Returns:
            Contact sheet image
        """
        if not frames:
            raise ValueError("No frames provided")

        analysis_lookup = {a.frame_index: a for a in analyses}
        thumbnails = []
        for frame in frames:
            analysis = analysis_lookup.get(frame.frame_index)
            thumbnails.append(self.generate_thumbnail(frame.frame, analysis))

        rows = (len(thumbnails) + cols - 1) // cols
        thumb_h, thumb_w = self.size[1], self.size[0]
        sheet = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)

        for i, thumb in enumerate(thumbnails):
            row = i // cols
            col = i % cols
            y = row * thumb_h
            x = col * thumb_w
            sheet[y : y + thumb_h, x : x + thumb_w] = thumb

        if output_path:
            cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.logger.info(f"Saved contact sheet: {output_path}")

        return sheet

