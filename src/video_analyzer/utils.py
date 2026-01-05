"""
Utility functions for video analysis.

Provides common helpers for logging, file operations, device detection,
and video metadata extraction.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Literal

import cv2
import numpy as np
import torch
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
)

console = Console()

DeviceType = Literal["cpu", "cuda", "mps", "auto"]


def setup_logging(level: str = "INFO") -> logging.Logger:
    """
    Configure logging with rich formatting.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    Returns:
        Configured logger instance
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    return logging.getLogger("video_analyzer")


def get_logger() -> logging.Logger:
    return logging.getLogger("video_analyzer")


def get_device(requested: DeviceType = "auto") -> torch.device:
    """Get the best available torch device, with fallback to CPU."""
    logger = get_logger()

    if requested == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using Apple MPS device")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU device")
        return device

    if requested == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")

    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            logger.warning("MPS requested but not available. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device("mps")

    return torch.device("cpu")


def validate_video_path(path: Path) -> Tuple[bool, str]:
    """
    Validate that a video file exists and is readable.

    Args:
        path: Path to the video file

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not path.exists():
        return False, f"Video file not found: {path}"

    if not path.is_file():
        return False, f"Path is not a file: {path}"

    supported_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    if path.suffix.lower() not in supported_extensions:
        return False, f"Unsupported video format: {path.suffix}. Supported: {supported_extensions}"

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False, (
            f"Cannot open video file: {path}. "
            "Make sure ffmpeg is installed and the file is not corrupted."
        )

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return False, f"Cannot read frames from video: {path}"

    return True, ""


def get_video_metadata(path: Path) -> dict:
    """
    Extract metadata from a video file.

    Args:
        path: Path to the video file

    Returns:
        Dictionary containing video metadata
    """
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_s = frame_count / fps if fps > 0 else 0

        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])

        return {
            "path": str(path.resolve()),
            "filename": path.name,
            "frame_count": frame_count,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "duration_s": round(duration_s, 2),
            "codec": codec,
            "resolution": f"{width}x{height}",
        }
    finally:
        cap.release()


def ensure_output_dir(path: Path) -> Path:
    """Ensure output directory exists, creating it if necessary."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_progress_bar() -> Progress:
    """Create a rich progress bar for frame processing."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def ms_to_timestamp(ms: float) -> str:
    """Convert milliseconds to timestamp string (HH:MM:SS.mmm or MM:SS.mmm)."""
    total_seconds = ms / 1000
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
    return f"{minutes:02d}:{seconds:06.3f}"


def seconds_to_timestamp(seconds: float) -> str:
    """Convert seconds to timestamp string."""
    return ms_to_timestamp(seconds * 1000)


def calculate_iou(box1: list, box2: list) -> float:
    """Calculate IoU between two [x, y, w, h] bounding boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    inter_area = (xi2 - xi1) * (yi2 - yi1)
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def smooth_detections(
    detections: list[dict],
    window_size: int = 3,
    min_occurrences: int = 2,
) -> list[dict]:
    """Filter detections to keep only those appearing at least min_occurrences times."""
    if len(detections) < window_size:
        return detections

    label_counts: dict[str, int] = {}
    for det in detections:
        label = det.get("label", "")
        label_counts[label] = label_counts.get(label, 0) + 1

    return [
        det for det in detections if label_counts.get(det.get("label", ""), 0) >= min_occurrences
    ]


def resize_frame(
    frame: np.ndarray,
    max_size: int = 1280,
) -> Tuple[np.ndarray, float]:
    """Resize frame to fit within max_size, preserving aspect ratio. Returns (frame, scale)."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_size:
        return frame, 1.0

    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def check_ffmpeg_available() -> bool:
    """Check if ffmpeg is available in the system."""
    import shutil
    return shutil.which("ffmpeg") is not None


def format_confidence(conf: float) -> str:
    """Format confidence (0-1) as percentage string."""
    return f"{conf * 100:.1f}%"


def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))

