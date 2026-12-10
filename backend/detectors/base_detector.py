from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np
from backend.models.detection_model import DetectionModel


@dataclass
class DetectorPrediction:
    model_id: str
    model_name: str
    model_version: str
    ai_score: float               # Raw [0, 1] synthetic / fake score
    human_score: float            # Raw [0, 1] human-origin score
    manipulation_score: float     # Raw [0, 1] edit / face-swap score
    model_confidence: float       # Distinct from probability: certainty margin [0, 1]
    predicted_class: str          # Maps to DetectionClass value
    is_calibrated: bool
    latency_ms: float
    supports_gradcam: bool = False
    supported_signals: list[str] = field(default_factory=list)
    raw_output: dict = field(default_factory=dict)


def clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-max(-50.0, min(50.0, x)))))


class BaseDetector(ABC):
    def __init__(self, model_record: DetectionModel):
        self.model = model_record
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load underlying weights or validate external API configuration."""

    @abstractmethod
    def predict_image(
        self,
        rgb_image: np.ndarray,
        face_crops: list[np.ndarray] | None = None,
    ) -> DetectorPrediction:
        """Run inference on an RGB uint8 numpy array."""

    def predict_batch(self, frames: list[np.ndarray]) -> list[DetectorPrediction]:
        return [self.predict_image(frame) for frame in frames]