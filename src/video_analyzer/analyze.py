"""
Computer vision analysis module for video frames.

Provides object detection (YOLO), scene classification (optional),
and OCR (optional) capabilities with a pluggable interface.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Protocol
import ssl

import numpy as np
import torch
from PIL import Image

ssl._create_default_https_context = ssl._create_unverified_context

from video_analyzer.extract import ExtractedFrame
from video_analyzer.utils import get_logger, get_device, DeviceType


class AnalysisMode(str, Enum):
    """Available analysis modes."""

    OBJECTS = "objects"
    SCENES = "scenes"
    ACTIONS = "actions"
    OCR = "ocr"
    ALL = "all"


@dataclass
class Detection:
    """A single object detection result."""

    label: str
    confidence: float
    bbox: list[float]  # [x, y, width, height] normalized or pixel coords
    bbox_format: str = "xywh"  # Format of bounding box

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "label": self.label,
            "conf": round(self.confidence, 4),
            "bbox": [round(x, 2) for x in self.bbox],
        }


@dataclass
class SceneResult:
    """Scene classification result."""

    label: str
    confidence: float
    top_k: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "label": self.label,
            "conf": round(self.confidence, 4),
            "top_k": [(label, round(conf, 4)) for label, conf in self.top_k],
        }


@dataclass
class OCRResult:
    """OCR text detection result."""

    text: str
    confidence: float
    bbox: list[float]  # Bounding box coordinates

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "text": self.text,
            "conf": round(self.confidence, 4),
            "bbox": [round(x, 2) for x in self.bbox],
        }


@dataclass
class FrameAnalysis:
    """Complete analysis results for a single frame."""

    frame_index: int
    timestamp_s: float
    detections: list[Detection] = field(default_factory=list)
    scene: Optional[SceneResult] = None
    ocr_results: list[OCRResult] = field(default_factory=list)
    motion_score: Optional[float] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            "t_s": round(self.timestamp_s, 3),
            "detections": [d.to_dict() for d in self.detections],
        }

        if self.scene:
            result["scene_top1"] = self.scene.to_dict()

        if self.ocr_results:
            result["ocr"] = [o.to_dict() for o in self.ocr_results]

        if self.motion_score is not None:
            result["motion_score"] = round(self.motion_score, 4)

        return result


@dataclass
class AnalysisConfig:
    """Configuration for video analysis."""

    modes: list[AnalysisMode] = field(default_factory=lambda: [AnalysisMode.OBJECTS])
    device: DeviceType = "auto"
    confidence_threshold: float = 0.25
    yolo_model: str = "yolo11n.pt"  # Default YOLO model
    scene_model: str = "resnet50"  # Default scene classification model
    enable_motion: bool = False
    batch_size: int = 1


class Detector(Protocol):
    """Protocol for object detectors."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a frame."""
        ...

    def detect_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        """Run detection on a batch of frames."""
        ...


class YOLODetector:
    """Object detector using Ultralytics YOLO models."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        device: str = "auto",
        confidence_threshold: float = 0.25,
    ):
        """
        Initialize YOLO detector.

        Args:
            model_name: YOLO model name (e.g., yolo11n.pt, yolov8s.pt)
            device: Device to run inference on
            confidence_threshold: Minimum confidence for detections
        """
        self.logger = get_logger()
        self.confidence_threshold = confidence_threshold

        from ultralytics import YOLO

        self.model = YOLO(model_name)
        if device == "auto":
            device = str(get_device("auto"))
        self.device = device
        self.logger.info(f"Loaded YOLO model: {model_name} on {device}")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run object detection on a single frame.

        Args:
            frame: BGR image array from OpenCV

        Returns:
            List of Detection objects
        """
        results = self.model(
            frame,
            device=self.device,
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                label = result.names[cls_id]

                x1, y1, x2, y2 = xyxy
                bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                detections.append(Detection(label=label, confidence=conf, bbox=bbox, bbox_format="xywh"))

        return detections

    def detect_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        """
        Run object detection on a batch of frames.

        Args:
            frames: List of BGR image arrays

        Returns:
            List of detection lists, one per frame
        """
        results = self.model(
            frames,
            device=self.device,
            conf=self.confidence_threshold,
            verbose=False,
        )

        all_detections = []
        for result in results:
            frame_detections = []
            if result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    label = result.names[cls_id]

                    x1, y1, x2, y2 = xyxy
                    bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]

                    frame_detections.append(
                        Detection(label=label, confidence=conf, bbox=bbox)
                    )

            all_detections.append(frame_detections)

        return all_detections


class SceneClassifier:
    """Scene classification using torchvision/timm models."""

    def __init__(
        self,
        model_name: str = "resnet50",
        device: str = "auto",
        top_k: int = 5,
    ):
        """
        Initialize scene classifier.

        Args:
            model_name: Model name from torchvision or timm
            device: Device to run inference on
            top_k: Number of top predictions to return
        """
        self.logger = get_logger()
        self.top_k = top_k
        self.device = get_device(device if device != "auto" else "auto")

        try:
            import torchvision.models as models
            from torchvision import transforms

            if model_name == "resnet50":
                self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
                self.weights = models.ResNet50_Weights.IMAGENET1K_V2
            elif model_name == "resnet18":
                self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                self.weights = models.ResNet18_Weights.IMAGENET1K_V1
            else:
                # Try loading from timm
                try:
                    import timm

                    self.model = timm.create_model(model_name, pretrained=True)
                    self.weights = None
                except ImportError:
                    self.logger.warning("timm not installed, using ResNet50")
                    self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
                    self.weights = models.ResNet50_Weights.IMAGENET1K_V2

            self.model = self.model.to(self.device)
            self.model.eval()

            if self.weights:
                self.transform = self.weights.transforms()
            else:
                self.transform = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])

            self._load_labels()

            self.logger.info(f"Loaded scene classifier: {model_name}")
        except Exception as e:
            self.logger.error(f"Failed to load scene classifier: {e}")
            raise

    def _load_labels(self) -> None:
        """Load ImageNet class labels."""
        if self.weights:
            self.labels = self.weights.meta["categories"]
        else:
            # Fallback to basic labels (first 10 for demo)
            self.labels = [f"class_{i}" for i in range(1000)]

    def classify(self, frame: np.ndarray) -> SceneResult:
        """Classify scene in a BGR frame."""
        rgb_frame = frame[:, :, ::-1]
        pil_image = Image.fromarray(rgb_frame)
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

        top_probs, top_indices = torch.topk(probabilities, self.top_k)
        top_k_results = [
            (self.labels[idx.item()], prob.item())
            for idx, prob in zip(top_indices, top_probs)
        ]

        return SceneResult(
            label=top_k_results[0][0],
            confidence=top_k_results[0][1],
            top_k=top_k_results,
        )


class OCREngine:
    """OCR engine using EasyOCR."""

    def __init__(self, languages: list[str] = None):
        """
        Initialize OCR engine.

        Args:
            languages: List of language codes (default: ['en'])
        """
        self.logger = get_logger()
        self.languages = languages or ["en"]

        try:
            import easyocr

            self.reader = easyocr.Reader(self.languages, gpu=torch.cuda.is_available())
            self.logger.info(f"Loaded EasyOCR for languages: {self.languages}")
        except ImportError:
            self.logger.warning(
                "EasyOCR not installed. Install with: pip install easyocr"
            )
            self.reader = None
        except Exception as e:
            self.logger.error(f"Failed to initialize EasyOCR: {e}")
            self.reader = None

    def extract_text(self, frame: np.ndarray, min_confidence: float = 0.3) -> list[OCRResult]:
        """Extract text from a BGR frame."""
        if self.reader is None:
            return []

        results = self.reader.readtext(frame)
        ocr_results = []
        for bbox, text, conf in results:
            if conf >= min_confidence:
                x_coords = [p[0] for p in bbox]
                y_coords = [p[1] for p in bbox]
                x, y = min(x_coords), min(y_coords)
                w, h = max(x_coords) - x, max(y_coords) - y
                ocr_results.append(OCRResult(text=text, confidence=float(conf), bbox=[float(x), float(y), float(w), float(h)]))
        return ocr_results


class MotionDetector:
    """Simple motion detector using optical flow."""

    def __init__(self):
        """Initialize motion detector."""
        self.prev_frame_gray = None
        self.logger = get_logger()

    def compute_motion_score(self, frame: np.ndarray) -> float:
        """Compute motion score using optical flow. Higher = more motion."""
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame_gray is None:
            self.prev_frame_gray = gray
            return 0.0

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_frame_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        motion_score = float(np.mean(magnitude))

        self.prev_frame_gray = gray
        return motion_score

    def reset(self) -> None:
        """Reset motion detector state."""
        self.prev_frame_gray = None


class VideoAnalyzer:
    """
    Main video analysis orchestrator.

    Coordinates object detection, scene classification, OCR,
    and motion detection based on configuration.
    """

    def __init__(self, config: Optional[AnalysisConfig] = None):
        """
        Initialize video analyzer.

        Args:
            config: Analysis configuration
        """
        self.config = config or AnalysisConfig()
        self.logger = get_logger()
        self._init_components()

    def _init_components(self) -> None:
        """Initialize analysis components based on configuration."""
        modes = self.config.modes
        if AnalysisMode.ALL in modes:
            modes = [AnalysisMode.OBJECTS, AnalysisMode.SCENES, AnalysisMode.OCR]

        self.detector = None
        self.scene_classifier = None
        self.ocr_engine = None
        self.motion_detector = None

        if AnalysisMode.OBJECTS in modes:
            self.detector = YOLODetector(
                model_name=self.config.yolo_model,
                device=self.config.device,
                confidence_threshold=self.config.confidence_threshold,
            )

        if AnalysisMode.SCENES in modes:
            try:
                self.scene_classifier = SceneClassifier(
                    model_name=self.config.scene_model,
                    device=self.config.device,
                )
            except Exception as e:
                self.logger.warning(f"Scene classifier disabled: {e}")

        if AnalysisMode.OCR in modes:
            self.ocr_engine = OCREngine()

        if self.config.enable_motion:
            self.motion_detector = MotionDetector()

    def analyze_frame(self, extracted_frame: ExtractedFrame) -> FrameAnalysis:
        """
        Analyze a single extracted frame.

        Args:
            extracted_frame: ExtractedFrame object

        Returns:
            FrameAnalysis with results
        """
        frame = extracted_frame.frame
        detections = self.detector.detect(frame) if self.detector else []
        scene = self.scene_classifier.classify(frame) if self.scene_classifier else None
        ocr_results = self.ocr_engine.extract_text(frame, self.config.confidence_threshold) if self.ocr_engine else []
        motion_score = self.motion_detector.compute_motion_score(frame) if self.motion_detector else None

        return FrameAnalysis(
            frame_index=extracted_frame.frame_index,
            timestamp_s=extracted_frame.timestamp_s,
            detections=detections,
            scene=scene,
            ocr_results=ocr_results,
            motion_score=motion_score,
        )

    def analyze_frames(
        self,
        frames: list[ExtractedFrame],
        show_progress: bool = True,
    ) -> list[FrameAnalysis]:
        """
        Analyze multiple frames.

        Args:
            frames: List of ExtractedFrame objects
            show_progress: Whether to show progress bar

        Returns:
            List of FrameAnalysis objects
        """
        from video_analyzer.utils import create_progress_bar

        results = []

        progress = create_progress_bar() if show_progress else None
        task = None
        if progress:
            progress.start()
            task = progress.add_task("Analyzing frames...", total=len(frames))

        try:
            for frame in frames:
                analysis = self.analyze_frame(frame)
                results.append(analysis)

                if progress and task is not None:
                    progress.update(task, advance=1)
        finally:
            if progress:
                progress.stop()

        self.logger.info(f"Analyzed {len(results)} frames")
        return results

    def reset(self) -> None:
        """Reset analyzer state (e.g., motion detector)."""
        if self.motion_detector:
            self.motion_detector.reset()

