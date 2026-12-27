"""実 PaddleOCR コンテナの試験。`SYNTH_OCR_MODELS` を指定したときだけ動く。"""
from __future__ import annotations

import io
import os

import pytest

from sherpa.ingest import ocr_engine
from sherpa.ingest.ocr_errors import OCRInferenceProcessError, OCRLeaseLostError
from tests.integration._paddle_container import MODELS_ENV, container_engine, container_exists

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not os.environ.get(MODELS_ENV),
        reason=f"{MODELS_ENV} 未指定（実 PaddleOCR の試験は明示的に有効にする）",
    ),
]

_SIZE = (1200, 420)


def _synthetic_png(*lines: str) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", _SIZE, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=110)
    for index, line in enumerate(lines):
        draw.text((60, 40 + index * 180), line, fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _alphanumerics(prediction: ocr_engine.OCRPrediction) -> str:
    # 空白での行の分かれ方はモデル次第なので、文字の並びだけを比べる
    text = "".join(line.text for line in prediction.observations)
    return "".join(char for char in text.upper() if char.isalnum())


def test_recognizes_synthetic_images_and_removes_container():
    ticks = []
    with container_engine() as engine:
        name = engine.container_name
        assert container_exists(name)
        assert engine.engine_profile_hash == ocr_engine.profile_hash()

        first = engine.predict_monitored(
            _synthetic_png("HARBOR 4827", "MAPLE 3695"),
            media_type="image/png",
            timeout_seconds=300,
            on_tick=lambda: ticks.append(None),
        )
        second = engine.predict_monitored(
            _synthetic_png("WINTER 7364"),
            media_type="image/png",
            timeout_seconds=300,
            on_tick=lambda: None,
        )

    recognized = _alphanumerics(first)
    for expected in ("HARBOR", "4827", "MAPLE", "3695"):
        assert expected in recognized
    assert _alphanumerics(second) == "WINTER7364"
    assert ticks
    for line in first.observations:
        x1, y1, x2, y2 = line.bbox
        assert 0 <= x1 < x2 <= _SIZE[0]
        assert 0 <= y1 < y2 <= _SIZE[1]
    assert not container_exists(name)


def test_supervisor_timeout_is_reported_as_timeout():
    with container_engine() as engine:
        name = engine.container_name
        with pytest.raises(TimeoutError, match="exceeded worker timeout"):
            engine.predict_monitored(
                _synthetic_png("HARBOR 4827"),
                media_type="image/png",
                timeout_seconds=0.01,
                on_tick=lambda: None,
            )
    assert not container_exists(name)


def test_interruption_removes_container_immediately():
    def lose_lease() -> None:
        raise OCRLeaseLostError("synthetic lease loss")

    with container_engine() as engine:
        image = _synthetic_png("HARBOR 4827")
        with pytest.raises(OCRLeaseLostError):
            engine.predict_monitored(
                image, media_type="image/png", timeout_seconds=300, on_tick=lose_lease
            )
        assert not container_exists(engine.container_name)
        with pytest.raises(OCRInferenceProcessError, match="already been stopped"):
            engine.predict(image, media_type="image/png")
