"""Tests for timeline aggregation and summary generation."""

import json
import tempfile
from pathlib import Path

import pytest

from video_analyzer.analyze import Detection, FrameAnalysis, SceneResult
from video_analyzer.summarize import (
    TimelineSegment,
    VideoReport,
    TimelineSummarizer,
)


class TestTimelineSegment:
    """Tests for TimelineSegment dataclass."""

    def test_segment_creation(self):
        """Test creating a timeline segment."""
        segment = TimelineSegment(
            start_s=0.0,
            end_s=5.0,
            objects=[{"label": "person", "avg_conf": 0.9, "count": 5}],
            scene="kitchen",
        )

        assert segment.start_s == 0.0
        assert segment.end_s == 5.0
        assert len(segment.objects) == 1
        assert segment.scene == "kitchen"

    def test_segment_to_dict(self):
        """Test segment serialization."""
        segment = TimelineSegment(
            start_s=0.0,
            end_s=5.0,
            objects=[{"label": "car", "avg_conf": 0.85, "count": 3}],
            notes="car detected",
        )

        d = segment.to_dict()
        assert d["start_s"] == 0.0
        assert d["end_s"] == 5.0
        assert d["notes"] == "car detected"


class TestVideoReport:
    """Tests for VideoReport dataclass."""

    def test_report_creation(self):
        """Test creating a video report."""
        report = VideoReport(
            video_info={"path": "test.mp4", "duration_s": 60.0},
            sampling_config={"fps": 2.0},
            timeline=[],
            frames=[],
            summary="Test summary",
        )

        assert report.video_info["duration_s"] == 60.0
        assert report.summary == "Test summary"

    def test_report_to_dict(self):
        """Test report serialization."""
        segment = TimelineSegment(start_s=0, end_s=5, objects=[])
        report = VideoReport(
            video_info={"path": "test.mp4"},
            sampling_config={"fps": 1.0},
            timeline=[segment],
            frames=[{"t_s": 0}],
            summary="Test",
        )

        d = report.to_dict()
        assert "video" in d
        assert "timeline" in d
        assert "summary" in d
        assert len(d["timeline"]) == 1

    def test_report_to_json(self):
        """Test report JSON conversion."""
        report = VideoReport(
            video_info={"path": "test.mp4"},
            sampling_config={"fps": 1.0},
            timeline=[],
            frames=[],
            summary="Test summary",
        )

        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert parsed["summary"] == "Test summary"

    def test_report_save(self):
        """Test saving report to file."""
        report = VideoReport(
            video_info={"path": "test.mp4"},
            sampling_config={"fps": 1.0},
            timeline=[],
            frames=[],
            summary="Test summary",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            report.save(path)

            assert path.exists()
            with open(path) as f:
                loaded = json.load(f)
            assert loaded["summary"] == "Test summary"


class TestTimelineSummarizer:
    """Tests for TimelineSummarizer class."""

    def test_summarizer_init(self):
        """Test summarizer initialization."""
        summarizer = TimelineSummarizer(
            segment_duration_s=10.0,
            smoothing_window=5,
        )

        assert summarizer.segment_duration_s == 10.0
        assert summarizer.smoothing_window == 5

    def test_aggregate_empty_timeline(self):
        """Test aggregating empty frame list."""
        summarizer = TimelineSummarizer()
        timeline = summarizer.aggregate_timeline([])
        assert timeline == []

    def test_aggregate_single_frame(self):
        """Test aggregating single frame."""
        summarizer = TimelineSummarizer(segment_duration_s=5.0)

        frames = [
            FrameAnalysis(
                frame_index=0,
                timestamp_s=0.0,
                detections=[Detection(label="person", confidence=0.9, bbox=[0, 0, 10, 10])],
            )
        ]

        timeline = summarizer.aggregate_timeline(frames)
        # Single frame should create one segment
        assert len(timeline) == 1
        assert timeline[0].start_s == 0.0

    def test_aggregate_multiple_frames(self):
        """Test aggregating multiple frames into segments."""
        summarizer = TimelineSummarizer(
            segment_duration_s=5.0,
            min_detection_count=1,
        )

        frames = [
            FrameAnalysis(
                frame_index=i,
                timestamp_s=float(i),
                detections=[Detection(label="person", confidence=0.9, bbox=[0, 0, 10, 10])],
            )
            for i in range(10)
        ]

        timeline = summarizer.aggregate_timeline(frames)

        # 10 frames over 10 seconds with 5s segments = 2 segments
        assert len(timeline) == 2
        assert timeline[0].start_s == 0.0
        assert timeline[0].end_s == 5.0
        assert timeline[1].start_s == 5.0

    def test_aggregate_with_scenes(self):
        """Test aggregation with scene classifications."""
        summarizer = TimelineSummarizer(segment_duration_s=10.0)

        frames = [
            FrameAnalysis(
                frame_index=i,
                timestamp_s=float(i),
                detections=[],
                scene=SceneResult(label="kitchen", confidence=0.8, top_k=[]),
            )
            for i in range(5)
        ]

        timeline = summarizer.aggregate_timeline(frames)

        assert len(timeline) == 1
        assert timeline[0].scene == "kitchen"

    def test_generate_summary_empty(self):
        """Test summary generation for empty timeline."""
        summarizer = TimelineSummarizer()
        summary = summarizer.generate_summary([], {"duration_s": 0})

        assert "No content detected" in summary

    def test_generate_summary_with_objects(self):
        """Test summary generation with objects."""
        summarizer = TimelineSummarizer()

        timeline = [
            TimelineSegment(
                start_s=0,
                end_s=5,
                objects=[
                    {"label": "person", "avg_conf": 0.9, "count": 10},
                    {"label": "car", "avg_conf": 0.8, "count": 5},
                ],
            )
        ]

        video_info = {"duration_s": 5.0}
        summary = summarizer.generate_summary(timeline, video_info)

        assert "person" in summary.lower()
        assert len(summary) > 0

    def test_detect_events(self):
        """Test event detection."""
        summarizer = TimelineSummarizer()

        frames = [
            FrameAnalysis(
                frame_index=0,
                timestamp_s=0.0,
                detections=[],
            ),
            FrameAnalysis(
                frame_index=1,
                timestamp_s=1.0,
                detections=[Detection(label="person", confidence=0.9, bbox=[0, 0, 10, 10])],
            ),
            FrameAnalysis(
                frame_index=2,
                timestamp_s=2.0,
                detections=[],
            ),
        ]

        events = summarizer.detect_events(frames)

        # Should detect person entering at frame 1 and exiting at frame 2
        enter_events = [e for e in events if e["type"] == "object_enter"]
        exit_events = [e for e in events if e["type"] == "object_exit"]

        assert len(enter_events) == 1
        assert enter_events[0]["label"] == "person"
        assert len(exit_events) == 1

    def test_create_report(self):
        """Test full report creation."""
        summarizer = TimelineSummarizer(segment_duration_s=5.0)

        frames = [
            FrameAnalysis(
                frame_index=i,
                timestamp_s=float(i),
                detections=[Detection(label="dog", confidence=0.85, bbox=[0, 0, 50, 50])],
            )
            for i in range(3)
        ]

        video_info = {"path": "test.mp4", "duration_s": 3.0, "fps": 30}
        sampling_config = {"fps": 1.0}

        report = summarizer.create_report(frames, video_info, sampling_config)

        assert isinstance(report, VideoReport)
        assert len(report.frames) == 3
        assert len(report.timeline) >= 1
        assert len(report.summary) > 0


class TestSegmentNotesGeneration:
    """Tests for segment notes generation."""

    def test_notes_single_object(self):
        """Test notes for single object detection."""
        summarizer = TimelineSummarizer()

        notes = summarizer._generate_segment_notes(
            objects=[{"label": "person", "avg_conf": 0.9, "count": 1}],
            scene=None,
            motion_level=None,
        )

        assert "person" in notes.lower()

    def test_notes_multiple_objects(self):
        """Test notes for multiple object detections."""
        summarizer = TimelineSummarizer()

        notes = summarizer._generate_segment_notes(
            objects=[
                {"label": "person", "avg_conf": 0.9, "count": 3},
                {"label": "car", "avg_conf": 0.8, "count": 2},
            ],
            scene=None,
            motion_level=None,
        )

        assert "person" in notes.lower()
        assert "car" in notes.lower()

    def test_notes_with_motion(self):
        """Test notes include motion level."""
        summarizer = TimelineSummarizer()

        notes = summarizer._generate_segment_notes(
            objects=[],
            scene=None,
            motion_level="high",
        )

        assert "motion" in notes.lower()

