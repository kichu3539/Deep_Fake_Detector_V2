from pathlib import Path
from sqlalchemy.orm import Session
from backend.detectors.base_detector import BaseDetector
from backend.detectors.external_api_detector import ExternalAPIDetector
from backend.detectors.keras_detector import KerasDetector
from backend.detectors.onnx_detector import ONNXDetector
from backend.detectors.pytorch_detector import PyTorchDetector
from backend.models.detection_model import DetectionModel, ModelFormat
from backend.security.encryption import sha256_hex


class ModelRegistry:
    """Loads and caches compatible detection adapters without hardcoding a single model."""

    def __init__(self):
        self._cache: dict[tuple[str, str], BaseDetector] = {}

    def _verify_file_integrity(self, model: DetectionModel) -> None:
        if not model.file_path:
            return
        path = Path(model.file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact for '{model.name}' is unavailable.")
        if model.file_sha256:
            actual = sha256_hex(path.read_bytes())
            if actual != model.file_sha256:
                raise ValueError(f"Integrity checksum mismatch for model '{model.name}'.")

    def instantiate(self, model: DetectionModel) -> BaseDetector:
        cache_key = (model.id, str(model.updated_at))
        if cache_key in self._cache:
            return self._cache[cache_key]

        self._verify_file_integrity(model)

        if model.model_format == ModelFormat.ONNX:
            detector: BaseDetector = ONNXDetector(model)
        elif model.model_format in (ModelFormat.PT, ModelFormat.PTH):
            detector = PyTorchDetector(model)
        elif model.model_format in (ModelFormat.H5, ModelFormat.KERAS, ModelFormat.SAVEDMODEL):
            detector = KerasDetector(model)
        elif model.model_format == ModelFormat.EXTERNAL_API:
            detector = ExternalAPIDetector(model)
        else:
            raise ValueError(f"Unsupported model format: {model.model_format}")

        detector.load()
        self._cache[cache_key] = detector
        return detector

    def get_compatible_detectors(self, db: Session, media_type: str) -> list[BaseDetector]:
        candidates = (
            db.query(DetectionModel)
            .filter(DetectionModel.is_enabled.is_(True))
            .order_by(DetectionModel.is_active.desc(), DetectionModel.priority.asc())
            .all()
        )
        compatible: list[BaseDetector] = []
        for record in candidates:
            supported = {t.strip().lower() for t in (record.supported_media_types or "").split(",") if t.strip()}
            if media_type.lower() in supported:
                compatible.append(self.instantiate(record))
        return compatible

    def clear_cache(self) -> None:
        self._cache.clear()


model_registry = ModelRegistry()