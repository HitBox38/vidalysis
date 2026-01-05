"""
Timeline aggregation and summary generation module.

Provides temporal smoothing, event detection, and natural language
summary generation from frame analysis results.
"""

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from video_analyzer.analyze import FrameAnalysis
from video_analyzer.utils import get_logger


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy types."""
    
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int_, np.intc, np.intp, np.int8,
                           np.int16, np.int32, np.int64, np.uint8, np.uint16,
                           np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


@dataclass
class TimelineSegment:
    """A segment in the video timeline with aggregated detections."""

    start_s: float
    end_s: float
    objects: list[dict] = field(default_factory=list)  # [{"label": str, "avg_conf": float, "count": int}]
    scene: Optional[str] = None
    scene_confidence: Optional[float] = None
    notes: str = ""
    motion_level: Optional[str] = None  # "low", "medium", "high"

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            "start_s": round(self.start_s, 2),
            "end_s": round(self.end_s, 2),
            "objects": self.objects,
        }
        if self.scene:
            result["scene"] = self.scene
        if self.scene_confidence:
            result["scene_confidence"] = round(self.scene_confidence, 3)
        if self.notes:
            result["notes"] = self.notes
        if self.motion_level:
            result["motion_level"] = self.motion_level
        return result


@dataclass
class VideoReport:
    """Complete video analysis report."""

    video_info: dict
    sampling_config: dict
    timeline: list[TimelineSegment]
    frames: list[dict]
    summary: str
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "video": self.video_info,
            "frames_sampling": self.sampling_config,
            "timeline": [seg.to_dict() for seg in self.timeline],
            "frames": self.frames,
            "summary": self.summary,
            "generated_at": self.generated_at,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, cls=NumpyJSONEncoder)

    def save(self, path: Path) -> None:
        """Save report to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())


class TimelineSummarizer:
    """
    Aggregates frame-level analysis into timeline segments
    and generates natural language summaries.
    """

    def __init__(
        self,
        segment_duration_s: float = 5.0,
        smoothing_window: int = 3,
        min_detection_count: int = 2,
    ):
        """
        Initialize timeline summarizer.

        Args:
            segment_duration_s: Duration of each timeline segment in seconds
            smoothing_window: Window size for detection smoothing
            min_detection_count: Minimum detections to include an object
        """
        self.segment_duration_s = segment_duration_s
        self.smoothing_window = smoothing_window
        self.min_detection_count = min_detection_count
        self.logger = get_logger()

    def aggregate_timeline(
        self,
        frame_analyses: list[FrameAnalysis],
    ) -> list[TimelineSegment]:
        """
        Aggregate frame analyses into timeline segments.

        Args:
            frame_analyses: List of FrameAnalysis objects

        Returns:
            List of TimelineSegment objects
        """
        if not frame_analyses:
            return []

        sorted_frames = sorted(frame_analyses, key=lambda f: f.timestamp_s)
        start_time = sorted_frames[0].timestamp_s
        end_time = sorted_frames[-1].timestamp_s

        # Handle edge case: single frame or all frames at same timestamp
        if start_time >= end_time:
            # Create a single segment for all frames
            segment = self._create_segment(
                start_time,
                start_time + self.segment_duration_s,
                sorted_frames
            )
            return [segment]

        segments = []
        current_start = start_time

        while current_start < end_time:
            segment_end = min(current_start + self.segment_duration_s, end_time)

            # Get frames in this segment
            segment_frames = [
                f for f in sorted_frames if current_start <= f.timestamp_s < segment_end
            ]

            if segment_frames:
                segment = self._create_segment(current_start, segment_end, segment_frames)
                segments.append(segment)

            current_start = segment_end

        # Handle frames at the exact end_time
        end_frames = [f for f in sorted_frames if f.timestamp_s == end_time]
        if end_frames and (not segments or segments[-1].end_s < end_time):
            segment = self._create_segment(end_time, end_time + self.segment_duration_s, end_frames)
            segments.append(segment)

        return segments

    def _create_segment(
        self,
        start_s: float,
        end_s: float,
        frames: list[FrameAnalysis],
    ) -> TimelineSegment:
        """Create a timeline segment from a group of frames."""
        object_stats: dict[str, list[float]] = defaultdict(list)
        for frame in frames:
            for det in frame.detections:
                object_stats[det.label].append(det.confidence)

        objects = []
        for label, confidences in object_stats.items():
            if len(confidences) >= self.min_detection_count:
                objects.append({
                    "label": label,
                    "avg_conf": round(sum(confidences) / len(confidences), 3),
                    "count": len(confidences),
                })

        objects.sort(key=lambda x: x["count"], reverse=True)

        scene_votes: dict[str, list[float]] = defaultdict(list)
        for frame in frames:
            if frame.scene:
                scene_votes[frame.scene.label].append(frame.scene.confidence)

        scene = None
        scene_confidence = None
        if scene_votes:
            most_common = max(scene_votes.keys(), key=lambda k: len(scene_votes[k]))
            scene = most_common
            scene_confidence = sum(scene_votes[most_common]) / len(scene_votes[most_common])

        motion_level = None
        motion_scores = [f.motion_score for f in frames if f.motion_score is not None]
        if motion_scores:
            avg_motion = sum(motion_scores) / len(motion_scores)
            if avg_motion < 1.0:
                motion_level = "low"
            elif avg_motion < 5.0:
                motion_level = "medium"
            else:
                motion_level = "high"

        notes = self._generate_segment_notes(objects, scene, motion_level)

        return TimelineSegment(
            start_s=start_s,
            end_s=end_s,
            objects=objects,
            scene=scene,
            scene_confidence=scene_confidence,
            notes=notes,
            motion_level=motion_level,
        )

    def _generate_segment_notes(
        self,
        objects: list[dict],
        scene: Optional[str],
        motion_level: Optional[str],
    ) -> str:
        """Generate human-readable notes for a segment."""
        notes_parts = []

        if objects:
            # Describe main objects
            main_objects = objects[:3]  # Top 3 most frequent
            obj_descriptions = []
            for obj in main_objects:
                label = obj["label"]
                count = obj["count"]
                if count > 1:
                    obj_descriptions.append(f"{label} (×{count})")
                else:
                    obj_descriptions.append(label)

            if len(obj_descriptions) == 1:
                notes_parts.append(f"{obj_descriptions[0]} detected")
            else:
                notes_parts.append(f"{', '.join(obj_descriptions)} present")

        if motion_level:
            motion_text = {
                "low": "minimal movement",
                "medium": "moderate activity",
                "high": "significant motion",
            }
            notes_parts.append(motion_text.get(motion_level, ""))

        return "; ".join(filter(None, notes_parts))

    def generate_summary(
        self,
        timeline: list[TimelineSegment],
        video_info: dict,
    ) -> str:
        """
        Generate a natural language summary of the video.

        Args:
            timeline: List of timeline segments
            video_info: Video metadata dictionary

        Returns:
            Natural language summary string
        """
        if not timeline:
            return "No content detected in the video."

        duration = video_info.get("duration_s", 0)
        all_objects: dict[str, int] = defaultdict(int)
        all_scenes: dict[str, int] = defaultdict(int)

        for segment in timeline:
            for obj in segment.objects:
                all_objects[obj["label"]] += obj["count"]
            if segment.scene:
                all_scenes[segment.scene] += 1

        summary_parts = []
        if duration > 0:
            summary_parts.append(
                f"This video is {duration:.1f} seconds long and was analyzed in "
                f"{len(timeline)} segments."
            )

        if all_objects:
            sorted_objects = sorted(
                all_objects.items(), key=lambda x: x[1], reverse=True
            )
            top_objects = sorted_objects[:5]

            if len(top_objects) == 1:
                obj, count = top_objects[0]
                summary_parts.append(f"The main subject is '{obj}' (detected {count} times).")
            else:
                obj_list = [f"'{obj}' ({count}×)" for obj, count in top_objects]
                summary_parts.append(f"Key objects detected: {', '.join(obj_list)}.")

        if all_scenes:
            sorted_scenes = sorted(
                all_scenes.items(), key=lambda x: x[1], reverse=True
            )
            top_scene = sorted_scenes[0][0]
            if len(sorted_scenes) > 1:
                summary_parts.append(
                    f"The setting appears to be primarily '{top_scene}', "
                    f"with some variation."
                )
            else:
                summary_parts.append(f"The scene is identified as '{top_scene}'.")

        if len(timeline) >= 2:
            first_segment = timeline[0]
            last_segment = timeline[-1]

            first_objects = [obj["label"] for obj in first_segment.objects[:2]]
            last_objects = [obj["label"] for obj in last_segment.objects[:2]]

            if first_objects and last_objects:
                if set(first_objects) != set(last_objects):
                    summary_parts.append(
                        f"The video begins with {', '.join(first_objects)} "
                        f"and ends with {', '.join(last_objects)}."
                    )

        motion_segments = [s for s in timeline if s.motion_level]
        if motion_segments:
            high_motion = sum(1 for s in motion_segments if s.motion_level == "high")
            if high_motion > len(motion_segments) / 2:
                summary_parts.append("The video contains significant movement and activity.")
            elif high_motion > 0:
                summary_parts.append("There are some periods of increased activity.")

        return " ".join(summary_parts)

    def detect_events(
        self,
        frame_analyses: list[FrameAnalysis],
    ) -> list[dict]:
        """
        Detect notable events like object appearance/disappearance.

        Args:
            frame_analyses: List of FrameAnalysis objects

        Returns:
            List of event dictionaries
        """
        events = []
        if len(frame_analyses) < 2:
            return events

        sorted_frames = sorted(frame_analyses, key=lambda f: f.timestamp_s)
        prev_objects: set[str] = set()

        for frame in sorted_frames:
            current_objects = {det.label for det in frame.detections}
            appeared = current_objects - prev_objects
            for obj in appeared:
                events.append({
                    "type": "object_enter",
                    "timestamp_s": frame.timestamp_s,
                    "label": obj,
                    "description": f"'{obj}' appears",
                })

            disappeared = prev_objects - current_objects
            for obj in disappeared:
                events.append({
                    "type": "object_exit",
                    "timestamp_s": frame.timestamp_s,
                    "label": obj,
                    "description": f"'{obj}' exits",
                })

            prev_objects = current_objects

        return events

    def create_report(
        self,
        frame_analyses: list[FrameAnalysis],
        video_info: dict,
        sampling_config: dict,
    ) -> VideoReport:
        """
        Create a complete video analysis report.

        Args:
            frame_analyses: List of FrameAnalysis objects
            video_info: Video metadata dictionary
            sampling_config: Frame sampling configuration

        Returns:
            VideoReport object
        """
        frames_data = [fa.to_dict() for fa in frame_analyses]
        timeline = self.aggregate_timeline(frame_analyses)
        summary = self.generate_summary(timeline, video_info)

        return VideoReport(
            video_info=video_info,
            sampling_config=sampling_config,
            timeline=timeline,
            frames=frames_data,
            summary=summary,
        )


class CloudSummaryRefiner:
    """
    Optional cloud-based summary refinement using LLMs.

    Only used when explicitly enabled and API key is available.
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize cloud summary refiner.

        Args:
            api_key: OpenAI API key (or from environment)
        """
        self.logger = get_logger()
        self.api_key = api_key
        self._client = None

    def _get_client(self):
        """Lazy initialization of OpenAI client."""
        if self._client is None:
            try:
                import os
                from openai import OpenAI

                key = self.api_key or os.environ.get("OPENAI_API_KEY")
                if not key:
                    raise ValueError("OpenAI API key not found")

                self._client = OpenAI(api_key=key)
            except ImportError:
                self.logger.error("openai package not installed")
                raise
        return self._client

    def refine_summary(
        self,
        base_summary: str,
        timeline_json: str,
        video_info: dict,
    ) -> str:
        """
        Refine summary using OpenAI GPT.

        Args:
            base_summary: Rule-based summary
            timeline_json: JSON string of timeline data
            video_info: Video metadata

        Returns:
            Refined summary string
        """
        try:
            client = self._get_client()

            prompt = f"""Given this video analysis data, write a clear and engaging 
            summary of what happens in the video.

Video Info: {video_info.get('filename', 'Unknown')} ({video_info.get('duration_s', 0):.1f}s)

Timeline Data:
{timeline_json}

Base Summary: {base_summary}

Write a refined summary in 2-3 sentences that naturally describes 
the video content. Be specific about what appears and any notable 
changes. Do not mention technical details like confidence scores."""

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that summarizes video content."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=300,
                temperature=0.7,
            )

            refined = response.choices[0].message.content
            return refined.strip() if refined else base_summary

        except Exception as e:
            self.logger.warning(f"Cloud refinement failed: {e}. Using base summary.")
            return base_summary

