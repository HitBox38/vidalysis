"""Tests for utility functions."""

import numpy as np
import pytest

from video_analyzer.utils import (
    ms_to_timestamp,
    seconds_to_timestamp,
    calculate_iou,
    smooth_detections,
    format_confidence,
    clamp,
    resize_frame,
)


class TestTimestampConversion:
    """Tests for timestamp conversion functions."""

    def test_ms_to_timestamp_simple(self):
        """Test milliseconds to timestamp conversion."""
        assert ms_to_timestamp(0) == "00:00.000"
        assert ms_to_timestamp(1000) == "00:01.000"
        assert ms_to_timestamp(60000) == "01:00.000"

    def test_ms_to_timestamp_with_decimals(self):
        """Test conversion with fractional milliseconds."""
        assert ms_to_timestamp(1500) == "00:01.500"
        assert ms_to_timestamp(90500) == "01:30.500"

    def test_ms_to_timestamp_hours(self):
        """Test conversion for durations over an hour."""
        # 1 hour
        assert ms_to_timestamp(3600000) == "01:00:00.000"
        # 1 hour, 30 minutes, 45.5 seconds
        assert ms_to_timestamp(5445500) == "01:30:45.500"

    def test_seconds_to_timestamp(self):
        """Test seconds to timestamp conversion."""
        assert seconds_to_timestamp(0) == "00:00.000"
        assert seconds_to_timestamp(65.5) == "01:05.500"


class TestIoUCalculation:
    """Tests for IoU calculation."""

    def test_perfect_overlap(self):
        """Test identical boxes have IoU of 1."""
        box = [0, 0, 100, 100]
        assert calculate_iou(box, box) == 1.0

    def test_no_overlap(self):
        """Test non-overlapping boxes have IoU of 0."""
        box1 = [0, 0, 50, 50]
        box2 = [100, 100, 50, 50]
        assert calculate_iou(box1, box2) == 0.0

    def test_partial_overlap(self):
        """Test partial overlap calculation."""
        box1 = [0, 0, 100, 100]
        box2 = [50, 50, 100, 100]
        # Intersection: 50x50 = 2500
        # Union: 10000 + 10000 - 2500 = 17500
        # IoU: 2500 / 17500 ≈ 0.143
        iou = calculate_iou(box1, box2)
        assert 0.14 < iou < 0.15

    def test_containing_box(self):
        """Test when one box contains another."""
        outer = [0, 0, 100, 100]
        inner = [25, 25, 50, 50]
        # Intersection: 50x50 = 2500
        # Union: 10000 (outer area)
        # IoU: 2500 / 10000 = 0.25
        iou = calculate_iou(outer, inner)
        assert iou == 0.25


class TestSmoothDetections:
    """Tests for detection smoothing."""

    def test_empty_list(self):
        """Test with empty detection list."""
        result = smooth_detections([])
        assert result == []

    def test_all_same_label(self):
        """Test when all detections have same label."""
        detections = [
            {"label": "person", "conf": 0.9},
            {"label": "person", "conf": 0.8},
            {"label": "person", "conf": 0.85},
        ]
        result = smooth_detections(detections, window_size=3, min_occurrences=2)
        assert len(result) == 3
        assert all(d["label"] == "person" for d in result)

    def test_filters_rare_detections(self):
        """Test that rare detections are filtered out."""
        detections = [
            {"label": "person", "conf": 0.9},
            {"label": "person", "conf": 0.8},
            {"label": "car", "conf": 0.7},  # Only appears once
        ]
        result = smooth_detections(detections, window_size=3, min_occurrences=2)
        assert len(result) == 2
        assert all(d["label"] == "person" for d in result)


class TestFormatConfidence:
    """Tests for confidence formatting."""

    def test_format_confidence(self):
        """Test confidence value formatting."""
        assert format_confidence(0.95) == "95.0%"
        assert format_confidence(0.5) == "50.0%"
        assert format_confidence(0.0) == "0.0%"
        assert format_confidence(1.0) == "100.0%"

    def test_format_confidence_decimals(self):
        """Test formatting with many decimal places."""
        assert format_confidence(0.123456) == "12.3%"


class TestClamp:
    """Tests for clamp function."""

    def test_clamp_in_range(self):
        """Test clamping value within range."""
        assert clamp(5, 0, 10) == 5
        assert clamp(0, 0, 10) == 0
        assert clamp(10, 0, 10) == 10

    def test_clamp_below_min(self):
        """Test clamping value below minimum."""
        assert clamp(-5, 0, 10) == 0

    def test_clamp_above_max(self):
        """Test clamping value above maximum."""
        assert clamp(15, 0, 10) == 10


class TestResizeFrame:
    """Tests for frame resizing."""

    def test_no_resize_needed(self):
        """Test when frame is smaller than max size."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        resized, scale = resize_frame(frame, max_size=200)
        assert scale == 1.0
        assert resized.shape == (100, 100, 3)

    def test_resize_large_frame(self):
        """Test resizing larger frame."""
        frame = np.zeros((1000, 500, 3), dtype=np.uint8)
        resized, scale = resize_frame(frame, max_size=500)
        assert scale == 0.5
        assert resized.shape[0] == 500  # Height scaled
        assert resized.shape[1] == 250  # Width scaled proportionally

    def test_resize_preserves_aspect_ratio(self):
        """Test that aspect ratio is preserved."""
        frame = np.zeros((400, 800, 3), dtype=np.uint8)
        resized, scale = resize_frame(frame, max_size=400)
        # Original aspect ratio: 800/400 = 2
        assert resized.shape[1] / resized.shape[0] == 2.0

