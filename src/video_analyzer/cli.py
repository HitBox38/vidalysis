"""
Command-line interface for video analysis.

Provides the `analyze-video` CLI command with comprehensive options
for frame extraction, CV analysis, and output generation.
"""

import sys
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from video_analyzer.analyze import AnalysisConfig, AnalysisMode, VideoAnalyzer
from video_analyzer.extract import ExtractConfig, FrameExtractor
from video_analyzer.summarize import TimelineSummarizer, CloudSummaryRefiner
from video_analyzer.utils import (
    setup_logging,
    get_logger,
    validate_video_path,
    get_video_metadata,
    ensure_output_dir,
    check_ffmpeg_available,
)
from video_analyzer.visualize import FrameVisualizer, VisualizationConfig

app = typer.Typer(
    name="analyze-video",
    help="Analyze video content using computer vision.",
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console()


class ModelChoice(str, Enum):
    """Available analysis model choices."""

    OBJECTS = "objects"
    SCENES = "scenes"
    ACTIONS = "actions"
    OCR = "ocr"
    ALL = "all"


class DeviceChoice(str, Enum):
    """Available compute device choices."""

    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"
    AUTO = "auto"


def version_callback(value: bool) -> None:
    """Display version information."""
    if value:
        from video_analyzer import __version__

        console.print(f"[bold blue]video-analyzer[/bold blue] version {__version__}")
        raise typer.Exit()


@app.command()
def analyze(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Path to input video file (mp4, mov, avi)",
            exists=True,
            readable=True,
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            help="Output directory for results",
        ),
    ] = Path("./output"),
    # Frame extraction options (mutually exclusive)
    fps: Annotated[
        Optional[float],
        typer.Option(
            "--fps",
            help="Frames per second to extract (mutually exclusive with --interval-ms)",
            min=0.1,
            max=60.0,
        ),
    ] = None,
    interval_ms: Annotated[
        Optional[float],
        typer.Option(
            "--interval-ms",
            help="Interval in milliseconds between frames (mutually exclusive with --fps)",
            min=10.0,
        ),
    ] = None,
    # Analysis options
    model: Annotated[
        ModelChoice,
        typer.Option(
            "--model",
            "-m",
            help="Analysis mode: objects, scenes, actions, ocr, or all",
        ),
    ] = ModelChoice.OBJECTS,
    device: Annotated[
        DeviceChoice,
        typer.Option(
            "--device",
            "-d",
            help="Compute device: cpu, cuda, mps, or auto",
        ),
    ] = DeviceChoice.AUTO,
    confidence_threshold: Annotated[
        float,
        typer.Option(
            "--confidence-threshold",
            "--conf",
            help="Minimum confidence threshold for detections",
            min=0.0,
            max=1.0,
        ),
    ] = 0.25,
    max_frames: Annotated[
        Optional[int],
        typer.Option(
            "--max-frames",
            help="Maximum number of frames to process",
            min=1,
        ),
    ] = None,
    # Output options
    annotate: Annotated[
        bool,
        typer.Option(
            "--annotate",
            "-a",
            help="Generate annotated frames and preview video",
        ),
    ] = False,
    preview_video: Annotated[
        bool,
        typer.Option(
            "--preview-video",
            help="Create annotated preview video (implies --annotate)",
        ),
    ] = False,
    # Advanced options
    yolo_model: Annotated[
        str,
        typer.Option(
            "--yolo-model",
            help="YOLO model to use (e.g., yolo11n.pt, yolov8s.pt)",
        ),
    ] = "yolo11n.pt",
    enable_motion: Annotated[
        bool,
        typer.Option(
            "--motion",
            help="Enable motion detection using optical flow",
        ),
    ] = False,
    segment_duration: Annotated[
        float,
        typer.Option(
            "--segment-duration",
            help="Timeline segment duration in seconds",
            min=1.0,
        ),
    ] = 5.0,
    cloud_refine: Annotated[
        bool,
        typer.Option(
            "--cloud-refine",
            help="Use cloud LLM to refine summary (requires OPENAI_API_KEY)",
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Enable verbose logging",
        ),
    ] = False,
    version: Annotated[
        Optional[bool],
        typer.Option(
            "--version",
            "-V",
            callback=version_callback,
            is_eager=True,
            help="Show version and exit",
        ),
    ] = None,
) -> None:
    """
    Analyze video content using computer vision.

    This tool extracts frames from a video file, runs object detection,
    scene classification, and optional OCR, then generates a comprehensive
    report with timeline and natural language summary.

    Example usage:

        analyze-video --input video.mp4 --out results --fps 2

        analyze-video -i video.mp4 -o out --model all --annotate

        analyze-video -i video.mp4 --interval-ms 500 --max-frames 100
    """
    setup_logging("DEBUG" if verbose else "INFO")
    logger = get_logger()

    if fps is not None and interval_ms is not None:
        console.print(
            "[red]Error:[/red] --fps and --interval-ms are mutually exclusive. Choose one.",
            style="bold",
        )
        raise typer.Exit(1)

    if fps is None and interval_ms is None:
        fps = 1.0

    if preview_video:
        annotate = True

    _display_banner()

    is_valid, error_msg = validate_video_path(input_path)
    if not is_valid:
        console.print(f"[red]Error:[/red] {error_msg}", style="bold")
        if "ffmpeg" in error_msg.lower():
            console.print(
                "[yellow]Tip:[/yellow] Install ffmpeg: "
                "[dim]brew install ffmpeg[/dim] (macOS) or "
                "[dim]apt install ffmpeg[/dim] (Ubuntu)"
            )
        raise typer.Exit(1)

    if preview_video and not check_ffmpeg_available():
        console.print(
            "[yellow]Warning:[/yellow] ffmpeg not found. "
            "Preview video may not be playable in all players."
        )

    try:
        video_info = get_video_metadata(input_path)
    except Exception as e:
        console.print(f"[red]Error reading video:[/red] {e}")
        raise typer.Exit(1)

    _display_video_info(video_info)
    output_dir = ensure_output_dir(output_dir)
    console.print(f"\n[blue]Output directory:[/blue] {output_dir}")

    extract_config = ExtractConfig(
        fps=fps,
        interval_ms=interval_ms,
        max_frames=max_frames,
        save_frames=annotate,
        output_dir=output_dir if annotate else None,
    )

    analysis_modes = [AnalysisMode(model.value)]
    if model == ModelChoice.ALL:
        analysis_modes = [AnalysisMode.OBJECTS, AnalysisMode.SCENES, AnalysisMode.OCR]

    analysis_config = AnalysisConfig(
        modes=analysis_modes,
        device=device.value,
        confidence_threshold=confidence_threshold,
        yolo_model=yolo_model,
        enable_motion=enable_motion,
    )

    _display_config(extract_config, analysis_config, annotate)

    try:
        console.print("\n[bold cyan]Phase 1: Frame Extraction[/bold cyan]")
        extractor = FrameExtractor(extract_config)
        frames = extractor.extract_to_list(input_path)

        if not frames:
            console.print("[red]Error:[/red] No frames extracted from video")
            raise typer.Exit(1)

        console.print(f"[green]✓[/green] Extracted {len(frames)} frames")

        console.print("\n[bold cyan]Phase 2: Computer Vision Analysis[/bold cyan]")
        analyzer = VideoAnalyzer(analysis_config)
        analyses = analyzer.analyze_frames(frames)
        console.print(f"[green]✓[/green] Analyzed {len(analyses)} frames")

        console.print("\n[bold cyan]Phase 3: Timeline & Summary Generation[/bold cyan]")
        summarizer = TimelineSummarizer(segment_duration_s=segment_duration)

        sampling_config = {
            "fps": fps,
            "interval_ms": interval_ms,
            "max_frames": max_frames,
        }

        report = summarizer.create_report(analyses, video_info, sampling_config)

        if cloud_refine:
            console.print("[dim]Refining summary with cloud LLM...[/dim]")
            try:
                import json

                refiner = CloudSummaryRefiner()
                timeline_json = json.dumps(
                    [seg.to_dict() for seg in report.timeline], indent=2
                )
                report.summary = refiner.refine_summary(
                    report.summary, timeline_json, video_info
                )
            except Exception as e:
                console.print(f"[yellow]Warning:[/yellow] Cloud refinement failed: {e}")

        console.print(f"[green]✓[/green] Generated timeline with {len(report.timeline)} segments")

        report_path = output_dir / "report.json"
        report.save(report_path)
        console.print(f"[green]✓[/green] Saved report: {report_path}")

        summary_path = output_dir / "summary.txt"
        with open(summary_path, "w") as f:
            f.write(report.summary)
        console.print(f"[green]✓[/green] Saved summary: {summary_path}")

        if annotate:
            console.print("\n[bold cyan]Phase 4: Visualization[/bold cyan]")
            visualizer = FrameVisualizer()
            frames_dir = output_dir / "frames_annotated"
            visualizer.save_annotated_frames(frames, analyses, frames_dir)
            console.print(f"[green]✓[/green] Saved annotated frames: {frames_dir}")

            if preview_video:
                preview_path = output_dir / "preview_annotated.mp4"
                output_fps = fps if fps else 1000 / (interval_ms or 1000)
                visualizer.create_preview_video(
                    frames, analyses, preview_path, fps=min(output_fps, 30.0)
                )
                console.print(f"[green]✓[/green] Created preview video: {preview_path}")

        _display_summary(report)
        console.print(
            Panel(
                f"[green bold]Analysis complete![/green bold]\n\n"
                f"Output directory: [blue]{output_dir}[/blue]\n"
                f"Report: [dim]report.json[/dim]\n"
                f"Summary: [dim]summary.txt[/dim]"
                + (f"\nFrames: [dim]frames_annotated/[/dim]" if annotate else "")
                + (f"\nPreview: [dim]preview_annotated.mp4[/dim]" if preview_video else ""),
                title="[bold]Results[/bold]",
                border_style="green",
            )
        )

    except KeyboardInterrupt:
        console.print("\n[yellow]Analysis interrupted by user[/yellow]")
        raise typer.Exit(130)
    except Exception as e:
        logger.exception("Analysis failed")
        console.print(f"\n[red]Error:[/red] {e}")
        raise typer.Exit(1)


def _display_banner() -> None:
    """Display application banner."""
    console.print(
        Panel(
            "[bold blue]Video Analyzer[/bold blue]\n"
            "[dim]Frame extraction & computer vision analysis[/dim]",
            border_style="blue",
        )
    )


def _display_video_info(info: dict) -> None:
    """Display video information table."""
    table = Table(title="Video Information", show_header=False, border_style="dim")
    table.add_column("Property", style="cyan")
    table.add_column("Value")

    table.add_row("File", info.get("filename", "Unknown"))
    table.add_row("Duration", f"{info.get('duration_s', 0):.2f} seconds")
    table.add_row("Resolution", info.get("resolution", "Unknown"))
    table.add_row("FPS", str(info.get("fps", "Unknown")))
    table.add_row("Codec", info.get("codec", "Unknown"))
    table.add_row("Total Frames", str(info.get("frame_count", 0)))

    console.print(table)


def _display_config(
    extract_config: ExtractConfig,
    analysis_config: AnalysisConfig,
    annotate: bool,
) -> None:
    """Display configuration summary."""
    table = Table(title="Configuration", show_header=False, border_style="dim")
    table.add_column("Setting", style="cyan")
    table.add_column("Value")

    if extract_config.fps:
        table.add_row("Sampling", f"{extract_config.fps} fps")
    else:
        table.add_row("Sampling", f"Every {extract_config.interval_ms}ms")

    if extract_config.max_frames:
        table.add_row("Max Frames", str(extract_config.max_frames))

    modes = [m.value for m in analysis_config.modes]
    table.add_row("Analysis Modes", ", ".join(modes))
    table.add_row("Device", analysis_config.device)
    table.add_row("Confidence", f"{analysis_config.confidence_threshold:.2f}")
    table.add_row("YOLO Model", analysis_config.yolo_model)
    table.add_row("Annotate", "Yes" if annotate else "No")

    console.print(table)


def _display_summary(report) -> None:
    """Display analysis summary."""
    console.print("\n[bold]Summary:[/bold]")
    console.print(Panel(report.summary, border_style="green"))

    # Show top detections
    if report.timeline:
        all_objects = {}
        for segment in report.timeline:
            for obj in segment.objects:
                label = obj["label"]
                if label not in all_objects:
                    all_objects[label] = 0
                all_objects[label] += obj["count"]

        if all_objects:
            sorted_objects = sorted(
                all_objects.items(), key=lambda x: x[1], reverse=True
            )[:5]

            table = Table(title="Top Detections", border_style="dim")
            table.add_column("Object", style="cyan")
            table.add_column("Count", justify="right")

            for label, count in sorted_objects:
                table.add_row(label, str(count))

            console.print(table)


@app.command()
def info(
    input_path: Annotated[
        Path,
        typer.Argument(help="Path to video file"),
    ],
) -> None:
    """Display video file information without processing."""
    is_valid, error_msg = validate_video_path(input_path)
    if not is_valid:
        console.print(f"[red]Error:[/red] {error_msg}")
        raise typer.Exit(1)

    video_info = get_video_metadata(input_path)
    _display_video_info(video_info)


@app.command()
def check() -> None:
    """Check system dependencies and available features."""
    console.print("[bold]System Check[/bold]\n")

    py_version = sys.version_info
    console.print(f"Python: {py_version.major}.{py_version.minor}.{py_version.micro}")

    deps = [
        ("opencv-python", "cv2"),
        ("ultralytics", "ultralytics"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("rich", "rich"),
        ("typer", "typer"),
        ("numpy", "numpy"),
        ("Pillow", "PIL"),
    ]

    optional_deps = [
        ("easyocr", "easyocr"),
        ("timm", "timm"),
        ("openai", "openai"),
    ]

    console.print("\n[bold]Core Dependencies:[/bold]")
    for name, module in deps:
        try:
            __import__(module)
            console.print(f"  [green]✓[/green] {name}")
        except ImportError:
            console.print(f"  [red]✗[/red] {name} [dim](not installed)[/dim]")

    console.print("\n[bold]Optional Dependencies:[/bold]")
    for name, module in optional_deps:
        try:
            __import__(module)
            console.print(f"  [green]✓[/green] {name}")
        except ImportError:
            console.print(f"  [yellow]○[/yellow] {name} [dim](not installed)[/dim]")

    # Check CUDA
    console.print("\n[bold]GPU Support:[/bold]")
    try:
        import torch

        if torch.cuda.is_available():
            console.print(f"  [green]✓[/green] CUDA: {torch.cuda.get_device_name(0)}")
        else:
            console.print("  [yellow]○[/yellow] CUDA not available")

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            console.print("  [green]✓[/green] Apple MPS available")
    except Exception:
        console.print("  [red]✗[/red] Could not check GPU support")

    # Check ffmpeg
    console.print("\n[bold]External Tools:[/bold]")
    if check_ffmpeg_available():
        console.print("  [green]✓[/green] ffmpeg")
    else:
        console.print("  [yellow]○[/yellow] ffmpeg [dim](optional, for video encoding)[/dim]")


if __name__ == "__main__":
    app()

