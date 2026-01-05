"""Tests for frame extraction module."""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import numpy as np
import pytest

from video_analyzer.extract import (
    ExtractConfig,
    ExtractedFrame,
    FrameExtractor,
    extract_frames_simple,
)


class TestExtractConfig:
    """Tests for ExtractConfig dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ExtractConfig()
        assert config.fps == 1.0
        assert config.interval_ms is None
        assert config.max_frames is None
        assert config.save_frames is False

    def test_fps_config(self):
        """Test FPS-based configuration."""
        config = ExtractConfig(fps=2.0)
        assert config.fps == 2.0
        assert config.sampling_interval_ms == 500.0

    def test_interval_ms_config(self):
        """Test interval-based configuration."""
        config = ExtractConfig(fps=None, interval_ms=250.0)
        assert config.interval_ms == 250.0
        assert config.sampling_interval_ms == 250.0

    def test_mutually_exclusive_error(self):
        """Test error when both fps and interval_ms specified."""
        with pytest.raises(ValueError, match="Cannot specify both"):
            ExtractConfig(fps=2.0, interval_ms=500.0)

    def test_invalid_fps_error(self):
        """Test error for invalid fps value."""
        with pytest.raises(ValueError, match="fps must be positive"):
            ExtractConfig(fps=-1.0)
        with pytest.raises(ValueError, match="fps must be positive"):
            ExtractConfig(fps=0)

    def test_invalid_interval_ms_error(self):
        """Test error for invalid interval_ms value."""
        with pytest.raises(ValueError, match="interval_ms must be positive"):
            ExtractConfig(fps=None, interval_ms=-100)
        with pytest.raises(ValueError, match="interval_ms must be positive"):
            ExtractConfig(fps=None, interval_ms=0)

    def test_save_frames_requires_output_dir(self):
        """Test that save_frames requires output_dir."""
        with pytest.raises(ValueError, match="output_dir required"):
            ExtractConfig(save_frames=True, output_dir=None)


class TestExtractedFrame:
    """Tests for ExtractedFrame dataclass."""

    def test_extracted_frame_creation(self):
        """Test creating an ExtractedFrame."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        extracted = ExtractedFrame(
            frame=frame,
            frame_index=0,
            original_frame_number=10,
            timestamp_ms=1000.0,
            timestamp_s=1.0,
        )

        assert extracted.frame_index == 0
        assert extracted.original_frame_number == 10
        assert extracted.timestamp_ms == 1000.0
        assert extracted.timestamp_s == 1.0
        assert extracted.path is None


class TestFrameExtractor:
    """Tests for FrameExtractor class."""

    def test_extractor_initialization(self):
        """Test extractor initialization with default config."""
        extractor = FrameExtractor()
        assert extractor.config is not None
        assert extractor.config.fps == 1.0

    def test_extractor_with_custom_config(self):
        """Test extractor with custom configuration."""
        config = ExtractConfig(fps=5.0, max_frames=10)
        extractor = FrameExtractor(config)
        assert extractor.config.fps == 5.0
        assert extractor.config.max_frames == 10

    def test_get_frame_timestamps(self):
        """Test frame timestamp calculation."""
        config = ExtractConfig(fps=2.0, max_frames=5)
        extractor = FrameExtractor(config)

        # Mock video metadata
        with patch("video_analyzer.extract.get_video_metadata") as mock_meta:
            mock_meta.return_value = {"duration_s": 10.0}

            timestamps = extractor.get_frame_timestamps(Path("dummy.mp4"))

            # At 2 fps, interval is 500ms
            assert len(timestamps) == 5  # Limited by max_frames
            assert timestamps[0] == 0.0
            assert timestamps[1] == 0.5
            assert timestamps[2] == 1.0

    def test_resize_frame_method(self):
        """Test internal frame resize method."""
        extractor = FrameExtractor()

        # Create a large frame
        large_frame = np.zeros((1000, 1500, 3), dtype=np.uint8)

        # Resize to max 500
        resized = extractor._resize_frame(large_frame, 500)

        # Should be 500x333 (maintaining aspect ratio)
        assert max(resized.shape[:2]) <= 500
        # Check aspect ratio preserved
        original_ratio = 1500 / 1000
        resized_ratio = resized.shape[1] / resized.shape[0]
        assert abs(original_ratio - resized_ratio) < 0.01

    def test_extract_invalid_video_path(self):
        """Test error handling for invalid video path."""
        extractor = FrameExtractor()

        with pytest.raises(ValueError, match="not found"):
            list(extractor.extract(Path("/nonexistent/video.mp4")))

    def test_extract_with_config(self):
        """Test extractor properly uses configuration."""
        config = ExtractConfig(fps=2.0, max_frames=5)
        extractor = FrameExtractor(config)

        # Verify config is stored
        assert extractor.config.fps == 2.0
        assert extractor.config.max_frames == 5
        assert extractor.config.sampling_interval_ms == 500.0


class TestExtractFramesSimple:
    """Tests for simple extraction function."""

    @patch("video_analyzer.extract.FrameExtractor")
    def test_extract_frames_simple(self, mock_extractor_class):
        """Test simple extraction wrapper function."""
        mock_extractor = Mock()
        mock_extractor.extract_to_list.return_value = []
        mock_extractor_class.return_value = mock_extractor

        result = extract_frames_simple(Path("test.mp4"), fps=2.0, max_frames=10)

        mock_extractor_class.assert_called_once()
        mock_extractor.extract_to_list.assert_called_once()

