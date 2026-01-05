"""
Frame extraction module for video analysis.

Provides functionality to extract frames from video files at configurable
intervals (FPS or milliseconds) with support for max frame limits.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Optional, Literal

import cv2
import numpy as np

from video_analyzer.utils import (
    get_logger,
    get_video_metadata,
    validate_video_path,
    create_progress_bar,
    ensure_output_dir,
)


@dataclass
class ExtractConfig:
    """Configuration for frame extraction."""

    # Sampling method: either fps or interval_ms (mutually exclusive)
    fps: Optional[float] = None
    interval_ms: Optional[float] = None

    # Maximum number of frames to extract
    max_frames: Optional[int] = None

    # Whether to save frames to disk
    save_frames: bool = False
    output_dir: Optional[Path] = None

    # Frame resize options
    max_frame_size: Optional[int] = None  # Max dimension for resizing

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        if self.fps is None and self.interval_ms is None:
            self.fps = 1.0  # Default: 1 frame per second

        if self.fps is not None and self.interval_ms is not None:
            raise ValueError("Cannot specify both fps and interval_ms. Choose one.")

        if self.fps is not None and self.fps <= 0:
            raise ValueError("fps must be positive")

        if self.interval_ms is not None and self.interval_ms <= 0:
            raise ValueError("interval_ms must be positive")

        if self.save_frames and self.output_dir is None:
            raise ValueError("output_dir required when save_frames is True")

    @property
    def sampling_interval_ms(self) -> float:
        """Get sampling interval in milliseconds."""
        if self.fps is not None:
            return 1000.0 / self.fps
        return self.interval_ms or 1000.0


@dataclass
class ExtractedFrame:
    """Container for an extracted frame with metadata."""

    frame: np.ndarray
    frame_index: int  # Sequential index of extracted frames (0, 1, 2, ...)
    original_frame_number: int  # Original frame number in video
    timestamp_ms: float  # Timestamp in milliseconds
    timestamp_s: float  # Timestamp in seconds
    path: Optional[Path] = None  # Path if saved to disk


class FrameExtractor:
    """
    Extract frames from video files at configurable intervals.

    Supports both FPS-based and interval-based sampling with optional
    frame saving and size limits.
    """

    def __init__(self, config: Optional[ExtractConfig] = None):
        """
        Initialize the frame extractor.

        Args:
            config: Extraction configuration. Uses defaults if None.
        """
        self.config = config or ExtractConfig()
        self.logger = get_logger()

    def extract(
        self,
        video_path: Path,
        show_progress: bool = True,
    ) -> Generator[ExtractedFrame, None, None]:
        """
        Extract frames from a video file.

        Args:
            video_path: Path to the video file
            show_progress: Whether to show progress bar

        Yields:
            ExtractedFrame objects containing frame data and metadata

        Raises:
            ValueError: If video path is invalid or unreadable
        """
        video_path = Path(video_path)
        is_valid, error_msg = validate_video_path(video_path)
        if not is_valid:
            raise ValueError(error_msg)

        metadata = get_video_metadata(video_path)
        self.logger.info(
            f"Processing video: {metadata['filename']} "
            f"({metadata['duration_s']}s, {metadata['fps']} fps, {metadata['resolution']})"
        )

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_ms = (total_frames / video_fps) * 1000 if video_fps > 0 else 0

        sampling_interval_ms = self.config.sampling_interval_ms
        estimated_frames = int(duration_ms / sampling_interval_ms) + 1
        if self.config.max_frames:
            estimated_frames = min(estimated_frames, self.config.max_frames)

        self.logger.info(
            f"Extracting ~{estimated_frames} frames at "
            f"{1000/sampling_interval_ms:.2f} fps (interval: {sampling_interval_ms:.1f}ms)"
        )

        output_dir = None
        if self.config.save_frames and self.config.output_dir:
            output_dir = ensure_output_dir(self.config.output_dir / "frames")
            self.logger.info(f"Saving frames to: {output_dir}")

        try:
            extracted_count = 0
            current_ms = 0.0

            progress = create_progress_bar() if show_progress else None
            task = None
            if progress:
                progress.start()
                task = progress.add_task("Extracting frames...", total=estimated_frames)

            while current_ms < duration_ms:
                if self.config.max_frames and extracted_count >= self.config.max_frames:
                    break

                cap.set(cv2.CAP_PROP_POS_MSEC, current_ms)
                ret, frame = cap.read()

                if not ret or frame is None:
                    current_ms += sampling_interval_ms
                    continue

                actual_frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                actual_timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

                if self.config.max_frame_size:
                    frame = self._resize_frame(frame, self.config.max_frame_size)

                frame_path = None
                if output_dir:
                    frame_path = output_dir / f"frame_{extracted_count:06d}.jpg"
                    cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                yield ExtractedFrame(
                    frame=frame,
                    frame_index=extracted_count,
                    original_frame_number=actual_frame_num,
                    timestamp_ms=actual_timestamp_ms,
                    timestamp_s=actual_timestamp_ms / 1000.0,
                    path=frame_path,
                )

                extracted_count += 1
                current_ms += sampling_interval_ms

                if progress and task is not None:
                    progress.update(task, completed=extracted_count)

            if progress:
                progress.stop()

            self.logger.info(f"Extracted {extracted_count} frames from video")

        finally:
            cap.release()

    def extract_to_list(
        self,
        video_path: Path,
        show_progress: bool = True,
    ) -> list[ExtractedFrame]:
        """
        Extract all frames and return as a list.

        Convenience method for cases where all frames are needed in memory.

        Args:
            video_path: Path to the video file
            show_progress: Whether to show progress bar

        Returns:
            List of ExtractedFrame objects
        """
        return list(self.extract(video_path, show_progress))

    def extract_single_frame(
        self,
        video_path: Path,
        timestamp_ms: float,
    ) -> Optional[ExtractedFrame]:
        """
        Extract a single frame at a specific timestamp.

        Args:
            video_path: Path to the video file
            timestamp_ms: Timestamp in milliseconds

        Returns:
            ExtractedFrame or None if extraction fails
        """
        video_path = Path(video_path)
        is_valid, error_msg = validate_video_path(video_path)
        if not is_valid:
            raise ValueError(error_msg)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
            ret, frame = cap.read()

            if not ret or frame is None:
                return None

            actual_frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            actual_timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            if self.config.max_frame_size:
                frame = self._resize_frame(frame, self.config.max_frame_size)

            return ExtractedFrame(
                frame=frame,
                frame_index=0,
                original_frame_number=actual_frame_num,
                timestamp_ms=actual_timestamp_ms,
                timestamp_s=actual_timestamp_ms / 1000.0,
                path=None,
            )
        finally:
            cap.release()

    def get_frame_timestamps(
        self,
        video_path: Path,
    ) -> list[float]:
        """
        Get list of timestamps (in seconds) where frames would be extracted.

        Useful for planning or previewing extraction without processing video.

        Args:
            video_path: Path to the video file

        Returns:
            List of timestamps in seconds
        """
        metadata = get_video_metadata(Path(video_path))
        duration_ms = metadata["duration_s"] * 1000

        timestamps = []
        current_ms = 0.0
        count = 0

        while current_ms < duration_ms:
            if self.config.max_frames and count >= self.config.max_frames:
                break

            timestamps.append(current_ms / 1000.0)
            current_ms += self.config.sampling_interval_ms
            count += 1

        return timestamps

    def _resize_frame(self, frame: np.ndarray, max_size: int) -> np.ndarray:
        """Resize frame to fit within max_size while preserving aspect ratio."""
        h, w = frame.shape[:2]
        if max(h, w) <= max_size:
            return frame

        scale = max_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)

        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def extract_frames_simple(
    video_path: Path,
    fps: float = 1.0,
    max_frames: Optional[int] = None,
) -> list[ExtractedFrame]:
    """
    Simple function to extract frames from a video.

    Convenience wrapper for quick frame extraction.

    Args:
        video_path: Path to the video file
        fps: Frames per second to extract
        max_frames: Maximum number of frames

    Returns:
        List of ExtractedFrame objects
    """
    config = ExtractConfig(fps=fps, max_frames=max_frames)
    extractor = FrameExtractor(config)
    return extractor.extract_to_list(video_path)

