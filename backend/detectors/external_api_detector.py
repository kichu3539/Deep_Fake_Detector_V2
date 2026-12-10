import io
import json
import time
import httpx
import numpy as np
from PIL import Image
from backend.detectors.base_detector import BaseDetector, DetectorPrediction, clamp01
from backend.models.analysis import DetectionClass
from backend.security.encryption import decrypt_secret


def _extract_dot_path(data: dict, path: str, default: float = 0.0) -> float:
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


class ExternalAPIDetector(BaseDetector):
    def __init__(self, model_record, http_client: httpx.Client | None = None):
        super().__init__(model_record)
        self._http_client = http_client
        self.api_key: str | None = None
        self.req_cfg: dict = json.loads(model_record.request_format_json or "{}")
        self.resp_map: dict = json.loads(model_record.response_mapping_json or "{}")

    def load(self) -> None:
        if not self.model.api_endpoint:
            raise ValueError("External API model endpoint is not configured.")
        if self.model.encrypted_api_key:
            self.api_key = decrypt_secret(self.model.encrypted_api_key)
        self._loaded = True

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        method = (self.model.api_auth_method or "bearer").lower()
        if self.api_key:
            if method == "bearer":
                headers["Authorization"] = f"Bearer {self.api_key}"
            elif method == "header":
                header_name = self.req_cfg.get("api_key_header", "X-API-Key")
                headers[header_name] = self.api_key
        return headers

    def predict_image(self, rgb_image: np.ndarray, face_crops: list[np.ndarray] | None = None) -> DetectorPrediction:
        if not self._loaded:
            self.load()

        buf = io.BytesIO()
        Image.fromarray(rgb_image).save(buf, format="JPEG", quality=92)
        buf.seek(0)

        field_name = self.req_cfg.get("file_field", "file")
        headers = self._build_headers()
        timeout = float(self.model.timeout_seconds or 30)
        retries = max(0, int(self.model.retry_count or 0))

        last_err: Exception | None = None
        body: dict = {}
        t0 = time.perf_counter()

        for _ in range(retries + 1):
            try:
                client = self._http_client or httpx.Client(timeout=timeout)
                close_after = self._http_client is None
                try:
                    resp = client.post(
                        self.model.api_endpoint,
                        headers=headers,
                        files={field_name: ("frame.jpg", buf.getvalue(), "image/jpeg")},
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    last_err = None
                    break
                finally:
                    if close_after:
                        client.close()
            except Exception as exc:
                last_err = exc

        if last_err is not None:
            raise RuntimeError(f"External detector request failed for model '{self.model.name}'.") from last_err

        latency_ms = (time.perf_counter() - t0) * 1000.0
        ai_score = clamp01(_extract_dot_path(body, self.resp_map.get("ai_score", "ai_score"), 0.0))
        human_score = clamp01(
            _extract_dot_path(body, self.resp_map.get("human_score", "human_score"), 1.0 - ai_score)
        )
        manip_score = clamp01(_extract_dot_path(body, self.resp_map.get("manipulation_score", "manipulation_score"), 0.0))
        confidence = clamp01(_extract_dot_path(body, self.resp_map.get("confidence", "confidence"), abs(ai_score - human_score)))

        threshold = float(self.model.threshold)
        if manip_score >= threshold:
            pred_class = DetectionClass.FACE_SWAPPED.value if self.req_cfg.get("task") == "face_swap" else DetectionClass.AI_EDITED.value
        elif ai_score >= threshold:
            pred_class = DetectionClass.AI_GENERATED.value
        elif human_score >= threshold and confidence >= 0.35:
            pred_class = DetectionClass.HUMAN_ORIGIN.value
        else:
            pred_class = DetectionClass.INCONCLUSIVE.value

        return DetectorPrediction(
            model_id=self.model.id,
            model_name=self.model.name,
            model_version=self.model.version,
            ai_score=round(ai_score, 4),
            human_score=round(human_score, 4),
            manipulation_score=round(manip_score, 4),
            model_confidence=round(confidence, 4),
            predicted_class=pred_class,
            is_calibrated=bool(self.model.is_calibrated),
            latency_ms=round(latency_ms, 2),
            supports_gradcam=False,
            supported_signals=["external_api_score"],
            raw_output={"mapped": True},
        )