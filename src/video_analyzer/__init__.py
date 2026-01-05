"""
Video Analyzer - A Python video analysis tool with frame extraction and CV understanding.

This package provides tools for:
- Frame extraction from video files at configurable intervals
- Object detection using YOLO models
- Scene classification using pretrained models
- OCR for text detection in frames
- Temporal aggregation and event detection
- Natural language summary generation
- Visualization with annotated frames and preview videos
"""

from video_analyzer.extract import FrameExtractor, ExtractConfig
from video_analyzer.analyze import VideoAnalyzer, AnalysisConfig, AnalysisMode
from video_analyzer.summarize import TimelineSummarizer, VideoReport
from video_analyzer.visualize import FrameVisualizer

__version__ = "0.1.0"
__all__ = [
    "FrameExtractor",
    "ExtractConfig",
    "VideoAnalyzer",
    "AnalysisConfig",
    "AnalysisMode",
    "TimelineSummarizer",
    "VideoReport",
    "FrameVisualizer",
]

