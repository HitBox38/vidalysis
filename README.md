# Video Analyzer

A Python video analysis tool for frame extraction and computer vision understanding. Analyze videos for objects, scenes, text, and motion, then get comprehensive reports and natural language summaries.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)

## Features

- **Frame Extraction**: Extract frames at configurable FPS or millisecond intervals
- **Object Detection**: Detect 80+ object categories using YOLO models (person, car, animal, etc.)
- **Scene Classification**: Identify scene types (kitchen, office, street, etc.)
- **OCR**: Extract text from video frames
- **Motion Detection**: Track movement using optical flow
- **Timeline Aggregation**: Smooth noisy detections and create event timelines
- **Natural Language Summaries**: Auto-generate descriptions of video content
- **Visualization**: Create annotated frames and preview videos

## Quick Start

### Installation

```bash
# Clone or create project
cd vidalysis

# Install with pip (recommended: use a virtual environment)
pip install -e .

# Or install with all optional features
pip install -e ".[all]"
```

### Basic Usage

```bash
# Analyze a video (basic object detection)
analyze-video --input video.mp4 --out results --fps 2

# Full analysis with annotations
analyze-video -i video.mp4 -o output --model all --annotate --preview-video

# Quick check with limited frames
analyze-video -i video.mp4 --max-frames 50 --fps 1
```

### Check System Dependencies

```bash
analyze-video check
```

## CLI Reference

```
analyze-video --help

Usage: analyze-video [OPTIONS]

Options:
  -i, --input PATH              Path to input video file (required)
  -o, --out PATH                Output directory [default: ./output]
  
  Frame Extraction:
  --fps FLOAT                   Frames per second to extract (0.1-60)
  --interval-ms FLOAT           Milliseconds between frames
  --max-frames INT              Maximum frames to process
  
  Analysis:
  -m, --model [objects|scenes|actions|ocr|all]
                                Analysis mode [default: objects]
  -d, --device [cpu|cuda|mps|auto]
                                Compute device [default: auto]
  --conf, --confidence-threshold FLOAT
                                Detection threshold [default: 0.25]
  --yolo-model TEXT             YOLO model name [default: yolo11n.pt]
  --motion                      Enable motion detection
  
  Output:
  -a, --annotate                Generate annotated frames
  --preview-video               Create preview video
  --segment-duration FLOAT      Timeline segment duration [default: 5.0]
  --cloud-refine                Use cloud LLM for summary
  
  -v, --verbose                 Enable verbose logging
  -V, --version                 Show version
```

## Example Output

### JSON Report (`report.json`)

```json
{
  "video": {
    "path": "/path/to/video.mp4",
    "duration_s": 30.5,
    "fps": 30.0,
    "resolution": "1920x1080"
  },
  "frames_sampling": {
    "fps": 2.0,
    "max_frames": null
  },
  "timeline": [
    {
      "start_s": 0.0,
      "end_s": 5.0,
      "objects": [
        {"label": "person", "avg_conf": 0.87, "count": 10},
        {"label": "chair", "avg_conf": 0.72, "count": 5}
      ],
      "scene": "office",
      "notes": "person (×10), chair (×5) present"
    },
    {
      "start_s": 5.0,
      "end_s": 10.0,
      "objects": [
        {"label": "person", "avg_conf": 0.91, "count": 8},
        {"label": "laptop", "avg_conf": 0.85, "count": 4}
      ],
      "scene": "office",
      "notes": "person (×8), laptop (×4) present"
    }
  ],
  "frames": [
    {
      "t_s": 0.0,
      "detections": [
        {"label": "person", "conf": 0.91, "bbox": [120, 50, 200, 450]}
      ],
      "scene_top1": {"label": "office", "conf": 0.78}
    }
  ],
  "summary": "This video is 30.5 seconds long..."
}
```

### Summary Text (`summary.txt`)

```
This video is 30.5 seconds long and was analyzed in 6 segments. Key objects 
detected: 'person' (45×), 'laptop' (12×), 'chair' (8×). The setting appears 
to be primarily 'office'. The video begins with person, chair and ends with 
person, laptop.
```

## Python API

```python
from pathlib import Path
from video_analyzer import (
    FrameExtractor, ExtractConfig,
    VideoAnalyzer, AnalysisConfig, AnalysisMode,
    TimelineSummarizer,
    FrameVisualizer
)

# Extract frames
extract_config = ExtractConfig(fps=2.0, max_frames=100)
extractor = FrameExtractor(extract_config)
frames = extractor.extract_to_list(Path("video.mp4"))

# Analyze frames
analysis_config = AnalysisConfig(
    modes=[AnalysisMode.OBJECTS, AnalysisMode.SCENES],
    confidence_threshold=0.3,
)
analyzer = VideoAnalyzer(analysis_config)
analyses = analyzer.analyze_frames(frames)

# Generate report
summarizer = TimelineSummarizer(segment_duration_s=5.0)
report = summarizer.create_report(
    analyses,
    video_info={"duration_s": 50.0, "path": "video.mp4"},
    sampling_config={"fps": 2.0}
)

# Save results
report.save(Path("output/report.json"))
print(report.summary)

# Visualize (optional)
visualizer = FrameVisualizer()
visualizer.save_annotated_frames(frames, analyses, Path("output/frames"))
```

## Models Used

### Object Detection (Default)

- **YOLO11n** (`yolo11n.pt`): Fast and accurate, 80 COCO classes
- Alternative: `yolov8s.pt`, `yolov8m.pt` for better accuracy

Detectable objects include: person, car, truck, bicycle, motorcycle, bus, train, boat, traffic light, fire hydrant, stop sign, dog, cat, horse, bird, laptop, cell phone, book, bottle, cup, and 60+ more.

### Scene Classification (Optional)

- **ResNet50** pretrained on ImageNet
- Recognizes 1000 categories including indoor/outdoor scenes

### OCR (Optional)

- **EasyOCR**: Multilingual text detection and recognition
- Install with: `pip install easyocr`

## Configuration

### Environment Variables

Create a `.env` file (copy from `env.example`):

```env
# OpenAI API Key (optional - for cloud summary refinement)
OPENAI_API_KEY=your_key_here

# Default settings
DEFAULT_DEVICE=auto
DEFAULT_CONFIDENCE=0.25
LOG_LEVEL=INFO
```

### Model Options

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| `yolo11n.pt` | Fast | Good | Quick analysis |
| `yolo11s.pt` | Medium | Better | Balanced |
| `yolo11m.pt` | Slow | Best | High accuracy |

## Output Structure

```
output/
├── report.json              # Full analysis report
├── summary.txt              # Natural language summary
├── frames/                  # Extracted frames (if --save-frames)
│   ├── frame_000000.jpg
│   └── ...
├── frames_annotated/        # Annotated frames (if --annotate)
│   ├── annotated_000000.jpg
│   └── ...
└── preview_annotated.mp4    # Preview video (if --preview-video)
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=video_analyzer --cov-report=html

# Run specific test file
pytest tests/test_utils.py -v
```

## Development

```bash
# Install development dependencies
pip install -e ".[dev]"

# Format code
black src/ tests/
ruff check src/ tests/ --fix

# Type checking
mypy src/
```

## Requirements

### Core Dependencies

- Python 3.10+
- opencv-python >= 4.8
- ultralytics >= 8.0 (YOLO)
- torch >= 2.0
- torchvision >= 0.15
- numpy >= 1.24
- typer >= 0.9
- rich >= 13.0
- pydantic >= 2.0

### Optional Dependencies

- **OCR**: `easyocr`
- **Scene Classification**: `timm`
- **Cloud Summary**: `openai`

### External Tools

- **ffmpeg** (recommended): For better video codec support

## Sample Videos for Testing

Test with sample videos:
- [Big Buck Bunny](https://peach.blender.org/download/) (Creative Commons)
- [Sintel Trailer](https://durian.blender.org/news/sintel-4k-dcp/) (Creative Commons)

Or use your own:
```bash
# Short test with webcam recording
ffmpeg -f avfoundation -i "0" -t 10 test_video.mp4

# Then analyze
analyze-video -i test_video.mp4 -o test_output --fps 2 -a
```

## Troubleshooting

### CUDA Not Detected

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Install CUDA-enabled PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Video Cannot Be Opened

Install ffmpeg:
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows
winget install ffmpeg
```

### Out of Memory

- Use `--max-frames` to limit processing
- Use smaller model (`yolo11n.pt`)
- Process at lower FPS (`--fps 0.5`)

## License

MIT License - See [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please read our contributing guidelines and submit PRs.

---

Built with OpenCV, Ultralytics YOLO, PyTorch, and Typer.

