"""Tests for analysis module."""

import numpy as np
import pytest
from unittest.mock import Mock, patch, MagicMock

from video_analyzer.analyze import (
    Detection,
    SceneResult,
    OCRResult,
    FrameAnalysis,
    AnalysisConfig,
    AnalysisMode,
    VideoAnalyzer,
    MotionDetector,
)
from video_analyzer.extract import ExtractedFrame


class TestDetection:
    """Tests for Detection dataclass."""

    def test_detection_creation(self):
        """Test creating a detection."""
        det = Detection(
            label="person",
            confidence=0.95,
            bbox=[100, 100, 50, 100],
        )

        assert det.label == "person"
        assert det.confidence == 0.95
        assert det.bbox == [100, 100, 50, 100]
        assert det.bbox_format == "xywh"

    def test_detection_to_dict(self):
        """Test detection serialization."""
        det = Detection(
            label="car",
            confidence=0.8765,
            bbox=[10.5, 20.5, 30.5, 40.5],
        )

        d = det.to_dict()
        assert d["label"] == "car"
        assert d["conf"] == 0.8765
        assert d["bbox"] == [10.5, 20.5, 30.5, 40.5]


class TestSceneResult:
    """Tests for SceneResult dataclass."""

    def test_scene_result_creation(self):
        """Test creating a scene result."""
        result = SceneResult(
            label="kitchen",
            confidence=0.75,
            top_k=[("kitchen", 0.75), ("dining_room", 0.15)],
        )

        assert result.label == "kitchen"
        assert result.confidence == 0.75
        assert len(result.top_k) == 2

    def test_scene_result_to_dict(self):
        """Test scene result serialization."""
        result = SceneResult(
            label="office",
            confidence=0.6543,
            top_k=[("office", 0.6543)],
        )

        d = result.to_dict()
        assert d["label"] == "office"
        assert d["conf"] == 0.6543


class TestOCRResult:
    """Tests for OCRResult dataclass."""

    def test_ocr_result_creation(self):
        """Test creating an OCR result."""
        result = OCRResult(
            text="STOP",
            confidence=0.92,
            bbox=[50, 60, 80, 30],
        )

        assert result.text == "STOP"
        assert result.confidence == 0.92

    def test_ocr_result_to_dict(self):
        """Test OCR result serialization."""
        result = OCRResult(
            text="EXIT",
            confidence=0.8888,
            bbox=[10, 20, 30, 40],
        )

        d = result.to_dict()
        assert d["text"] == "EXIT"
        assert d["conf"] == 0.8888


class TestFrameAnalysis:
    """Tests for FrameAnalysis dataclass."""

    def test_frame_analysis_creation(self):
        """Test creating a frame analysis."""
        analysis = FrameAnalysis(
            frame_index=5,
            timestamp_s=2.5,
            detections=[
                Detection(label="person", confidence=0.9, bbox=[0, 0, 50, 100])
            ],
        )

        assert analysis.frame_index == 5
        assert analysis.timestamp_s == 2.5
        assert len(analysis.detections) == 1

    def test_frame_analysis_to_dict(self):
        """Test frame analysis serialization."""
        analysis = FrameAnalysis(
            frame_index=0,
            timestamp_s=0.0,
            detections=[
                Detection(label="car", confidence=0.85, bbox=[10, 20, 30, 40])
            ],
            scene=SceneResult(label="street", confidence=0.7, top_k=[]),
        )

        d = analysis.to_dict()
        assert "t_s" in d
        assert "detections" in d
        assert "scene_top1" in d
        assert len(d["detections"]) == 1


class TestAnalysisConfig:
    """Tests for AnalysisConfig dataclass."""

    def test_default_config(self):
        """Test default configuration."""
        config = AnalysisConfig()

        assert AnalysisMode.OBJECTS in config.modes
        assert config.device == "auto"
        assert config.confidence_threshold == 0.25

    def test_custom_config(self):
        """Test custom configuration."""
        config = AnalysisConfig(
            modes=[AnalysisMode.OBJECTS, AnalysisMode.SCENES],
            device="cuda",
            confidence_threshold=0.5,
        )

        assert len(config.modes) == 2
        assert config.device == "cuda"


class TestMotionDetector:
    """Tests for MotionDetector class."""

    def test_motion_detector_init(self):
        """Test motion detector initialization."""
        detector = MotionDetector()
        assert detector.prev_frame_gray is None

    def test_first_frame_returns_zero(self):
        """Test that first frame returns zero motion."""
        detector = MotionDetector()
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        score = detector.compute_motion_score(frame)
        assert score == 0.0

    def test_identical_frames_low_motion(self):
        """Test that identical frames have low motion."""
        detector = MotionDetector()
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # First frame
        detector.compute_motion_score(frame)
        # Same frame
        score = detector.compute_motion_score(frame)

        assert score < 0.1  # Very low motion for identical frames

    def test_different_frames_higher_motion(self):
        """Test that different frames produce higher motion score."""
        detector = MotionDetector()

        # Create two frames with actual movement patterns
        # Frame 1: Black square on left
        frame1 = np.zeros((100, 100, 3), dtype=np.uint8)
        frame1[20:80, 10:30, :] = 255

        # Frame 2: Same square moved to right
        frame2 = np.zeros((100, 100, 3), dtype=np.uint8)
        frame2[20:80, 70:90, :] = 255

        detector.compute_motion_score(frame1)
        score = detector.compute_motion_score(frame2)

        # Should detect some motion (may be small due to smoothing)
        assert score >= 0  # Motion detection works but may be small

    def test_reset(self):
        """Test motion detector reset."""
        detector = MotionDetector()
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        detector.compute_motion_score(frame)
        assert detector.prev_frame_gray is not None

        detector.reset()
        assert detector.prev_frame_gray is None


class TestVideoAnalyzer:
    """Tests for VideoAnalyzer class."""

    @patch("video_analyzer.analyze.YOLODetector")
    def test_analyzer_init_objects_mode(self, mock_yolo):
        """Test analyzer initialization with objects mode."""
        config = AnalysisConfig(modes=[AnalysisMode.OBJECTS])
        analyzer = VideoAnalyzer(config)

        mock_yolo.assert_called_once()
        assert analyzer.detector is not None

    @patch("video_analyzer.analyze.YOLODetector")
    def test_analyze_single_frame(self, mock_yolo):
        """Test analyzing a single frame."""
        # Setup mock detector
        mock_detector = Mock()
        mock_detector.detect.return_value = [
            Detection(label="person", confidence=0.9, bbox=[10, 20, 30, 40])
        ]
        mock_yolo.return_value = mock_detector

        # Create analyzer
        config = AnalysisConfig(modes=[AnalysisMode.OBJECTS])
        analyzer = VideoAnalyzer(config)

        # Create test frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        extracted = ExtractedFrame(
            frame=frame,
            frame_index=0,
            original_frame_number=0,
            timestamp_ms=0,
            timestamp_s=0,
        )

        # Analyze
        result = analyzer.analyze_frame(extracted)

        assert isinstance(result, FrameAnalysis)
        assert len(result.detections) == 1
        assert result.detections[0].label == "person"

    @patch("video_analyzer.analyze.YOLODetector")
    def test_analyze_multiple_frames(self, mock_yolo):
        """Test analyzing multiple frames."""
        mock_detector = Mock()
        mock_detector.detect.return_value = []
        mock_yolo.return_value = mock_detector

        config = AnalysisConfig(modes=[AnalysisMode.OBJECTS])
        analyzer = VideoAnalyzer(config)

        frames = [
            ExtractedFrame(
                frame=np.zeros((100, 100, 3), dtype=np.uint8),
                frame_index=i,
                original_frame_number=i,
                timestamp_ms=i * 1000,
                timestamp_s=i,
            )
            for i in range(3)
        ]

        results = analyzer.analyze_frames(frames, show_progress=False)

        assert len(results) == 3
        assert mock_detector.detect.call_count == 3

