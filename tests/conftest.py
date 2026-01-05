"""Pytest configuration and fixtures."""

import tempfile
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def sample_frame():
    """Create a sample BGR frame for testing."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def small_frame():
    """Create a small frame for fast testing."""
    return np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_detection():
    """Create a sample detection for testing."""
    from video_analyzer.analyze import Detection

    return Detection(
        label="person",
        confidence=0.92,
        bbox=[100, 150, 80, 200],
    )


@pytest.fixture
def sample_frame_analysis():
    """Create a sample frame analysis for testing."""
    from video_analyzer.analyze import Detection, FrameAnalysis, SceneResult

    return FrameAnalysis(
        frame_index=0,
        timestamp_s=0.5,
        detections=[
            Detection(label="person", confidence=0.9, bbox=[100, 100, 50, 100]),
            Detection(label="car", confidence=0.85, bbox=[200, 200, 80, 60]),
        ],
        scene=SceneResult(label="street", confidence=0.7, top_k=[]),
    )


@pytest.fixture
def sample_extracted_frame(sample_frame):
    """Create a sample extracted frame for testing."""
    from video_analyzer.extract import ExtractedFrame

    return ExtractedFrame(
        frame=sample_frame,
        frame_index=0,
        original_frame_number=15,
        timestamp_ms=500,
        timestamp_s=0.5,
    )


@pytest.fixture
def mock_video_metadata():
    """Sample video metadata dictionary."""
    return {
        "path": "/path/to/test_video.mp4",
        "filename": "test_video.mp4",
        "frame_count": 300,
        "fps": 30.0,
        "width": 1920,
        "height": 1080,
        "duration_s": 10.0,
        "codec": "h264",
        "resolution": "1920x1080",
    }

