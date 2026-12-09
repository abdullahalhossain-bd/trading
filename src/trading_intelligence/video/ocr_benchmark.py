"""Reproducible, opt-in OCR benchmark for manually labelled chart frames.

Manifest format: one JSON object per line with an image path and ground_truth.
No OCR output is treated as verified market data.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any


class BenchmarkManifestError(ValueError):
    """Raised when a benchmark manifest is malformed."""


def _edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, char_left in enumerate(left, start=1):
        current = [row]
        for column, char_right in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (char_left != char_right),
                )
            )
        previous = current
    return previous[-1]


def _normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _normalize_number(value: str) -> str:
    return re.sub(r"[^0-9.\-]", "", value.replace(",", ""))


def _sequence_edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, item_left in enumerate(left, start=1):
        current = [row]
        for column, item_right in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (item_left != item_right),
                )
            )
        previous = current
    return previous[-1]


def _word_error_rate(reference: str, hypothesis: str) -> float:
    expected = _normalize_text(reference).split()
    actual = _normalize_text(hypothesis).split()
    if not expected:
        return 0.0 if not actual else 1.0
    return _sequence_edit_distance(expected, actual) / len(expected)


def _character_error_rate(reference: str, hypothesis: str) -> float:
    expected = _normalize_text(reference)
    actual = _normalize_text(hypothesis)
    if not expected:
        return 0.0 if not actual else 1.0
    return _edit_distance(expected, actual) / len(expected)


def _polygon_to_xyxy(box: Any) -> list[float] | None:
    try:
        if hasattr(box, "tolist"):
            box = box.tolist()
        if len(box) == 4 and all(isinstance(value, (int, float)) for value in box):
            x1, y1, x2, y2 = (float(value) for value in box)
            return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        points = [[float(point[0]), float(point[1])] for point in box]
        if not points:
            return None
        return [
            min(point[0] for point in points),
            min(point[1] for point in points),
            max(point[0] for point in points),
            max(point[1] for point in points),
        ]
    except (IndexError, TypeError, ValueError):
        return None


def _iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def score_observations(ground_truth: dict[str, Any], words: list[dict[str, Any]]) -> dict[str, Any]:
    """Score OCR text and optional chart-specific labels/boxes against reviewed truth."""
    hypothesis = " ".join(str(word.get("text", "")) for word in words).strip()
    expected_text = str(ground_truth.get("text") or "").strip()
    result: dict[str, Any] = {
        "recognized_text": hypothesis,
        "word_count": len(words),
        "mean_confidence": (
            round(statistics.fmean(float(word.get("confidence", 0.0)) for word in words), 4)
            if words
            else None
        ),
    }
    if expected_text:
        result["cer"] = round(_character_error_rate(expected_text, hypothesis), 6)
        result["wer"] = round(_word_error_rate(expected_text, hypothesis), 6)

    normalized = _normalize_text(hypothesis)
    for field in ("symbol", "timeframe"):
        expected = str(ground_truth.get(field) or "").strip()
        if expected:
            result[f"{field}_exact"] = _normalize_text(expected) in normalized

    expected_prices = [
        _normalize_number(str(value)) for value in ground_truth.get("price_labels", [])
    ]
    expected_prices = [value for value in expected_prices if value]
    if expected_prices:
        actual_text = hypothesis.replace(",", "")
        actual_numbers = {
            _normalize_number(value)
            for value in re.findall(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?", actual_text)
        }
        result["price_label_recall"] = round(
            sum(value in actual_numbers for value in expected_prices) / len(expected_prices),
            6,
        )
        result["price_labels_expected"] = len(expected_prices)

    expected_boxes = ground_truth.get("boxes") or []
    box_scores: list[float] = []
    for expected in expected_boxes:
        expected_box = _polygon_to_xyxy(expected.get("box"))
        expected_label = _normalize_text(str(expected.get("text", "")))
        if expected_box is None or not expected_label:
            continue
        candidates = [
            _iou(expected_box, observed_box)
            for word in words
            if _normalize_text(str(word.get("text", ""))) == expected_label
            and (observed_box := _polygon_to_xyxy(word.get("box"))) is not None
        ]
        box_scores.append(max(candidates, default=0.0))
    if box_scores:
        result["mean_matched_box_iou"] = round(statistics.fmean(box_scores), 6)
        result["boxes_expected"] = len(box_scores)
    return result


def load_manifest(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BenchmarkManifestError(f"Cannot read manifest: {exc}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BenchmarkManifestError(
                f"Invalid JSON on manifest line {line_number}: {exc.msg}"
            ) from exc
        if not isinstance(item, dict) or not isinstance(item.get("ground_truth"), dict):
            raise BenchmarkManifestError(
                f"Manifest line {line_number} needs an object and ground_truth object."
            )
        image = item.get("image")
        if not isinstance(image, str) or not image.strip():
            raise BenchmarkManifestError(f"Manifest line {line_number} has no image path.")
        image_path = Path(image)
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        if not image_path.is_file():
            raise BenchmarkManifestError(
                f"Image on manifest line {line_number} does not exist: {image_path}"
            )
        samples.append({"image_path": image_path.resolve(), "ground_truth": item["ground_truth"]})
    if not samples:
        raise BenchmarkManifestError("Manifest contains no labelled chart images.")
    return samples


def _tesseract_words(image_path: Path) -> list[dict[str, Any]]:
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:
        raise RuntimeError("Tesseract benchmark requires: pip install -e '.[ocr]'") from exc

    data = pytesseract.image_to_data(
        str(image_path),
        output_type=Output.DICT,
        config="--psm 6",
    )
    words: list[dict[str, Any]] = []
    for index, raw_text in enumerate(data.get("text", [])):
        value = str(raw_text).strip()
        if not value:
            continue
        try:
            confidence = max(0.0, min(1.0, float(data["conf"][index]) / 100.0))
            x, y = float(data["left"][index]), float(data["top"][index])
            width, height = float(data["width"][index]), float(data["height"][index])
        except (IndexError, TypeError, ValueError):
            confidence, x, y, width, height = 0.0, 0.0, 0.0, 0.0, 0.0
        words.append(
            {
                "text": value,
                "confidence": confidence,
                "box": [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
            }
        )
    return words


def _paddle_words(image_path: Path, adapter: Any) -> list[dict[str, Any]]:
    return adapter.recognize(image_path)["words"]


def _variant_paths(
    image_path: Path, requested: Iterable[str]
) -> tuple[dict[str, Path], tempfile.TemporaryDirectory[str]]:
    variants = list(requested)
    if variants == ["original"]:
        return {"original": image_path}, tempfile.TemporaryDirectory(prefix="chart-ocr-")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Image variants require OpenCV: pip install -e '.[video]'") from exc

    from trading_intelligence.video.chart_image_quality import prepare_chart_image

    prepared = prepare_chart_image(str(image_path))
    temporary = tempfile.TemporaryDirectory(prefix="chart-ocr-")
    paths = {"original": image_path}
    for name in variants:
        if name == "original":
            continue
        if name not in prepared["variants"]:
            temporary.cleanup()
            raise ValueError(f"Unknown image variant: {name}")
        destination = Path(temporary.name) / f"{name}{image_path.suffix or '.png'}"
        if not cv2.imwrite(str(destination), prepared["variants"][name]):
            temporary.cleanup()
            raise RuntimeError(f"Could not write image variant: {name}")
        paths[name] = destination
    return paths, temporary


def run_benchmark(
    samples: list[dict[str, Any]],
    *,
    engines: list[str],
    variants: list[str],
) -> list[dict[str, Any]]:
    """Run requested OCR engines; individual failures remain visible in the report."""
    if any(engine not in {"tesseract", "paddleocr"} for engine in engines):
        raise ValueError("Supported engines are: tesseract, paddleocr.")
    if not variants or any(
        variant not in {"original", "grayscale", "clahe", "adaptive_threshold", "otsu_threshold"}
        for variant in variants
    ):
        raise ValueError("One or more image variants are invalid.")

    paddle_adapter: Any | None = None
    records: list[dict[str, Any]] = []
    for sample in samples:
        image_path = Path(sample["image_path"])
        try:
            image_variants, temporary = _variant_paths(image_path, variants)
        except Exception as exc:
            for engine in engines:
                records.append(
                    {
                        "image": str(image_path),
                        "engine": engine,
                        "variant": ",".join(variants),
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            continue

        try:
            for engine in engines:
                for variant, variant_path in image_variants.items():
                    started = time.perf_counter()
                    try:
                        if engine == "tesseract":
                            words = _tesseract_words(variant_path)
                        else:
                            if paddle_adapter is None:
                                from trading_intelligence.video.paddle_ocr import PaddleOCRAdapter

                                paddle_adapter = PaddleOCRAdapter()
                            words = _paddle_words(variant_path, paddle_adapter)
                        latency_ms = (time.perf_counter() - started) * 1000
                        records.append(
                            {
                                "image": str(image_path),
                                "engine": engine,
                                "variant": variant,
                                "status": "ok",
                                "latency_ms": round(latency_ms, 3),
                                **score_observations(sample["ground_truth"], words),
                            }
                        )
                    except Exception as exc:
                        records.append(
                            {
                                "image": str(image_path),
                                "engine": engine,
                                "variant": variant,
                                "status": "failed",
                                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
        finally:
            temporary.cleanup()
    return records


def summarize_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault((record["engine"], record["variant"]), []).append(record)

    summaries = []
    metric_names = (
        "cer",
        "wer",
        "symbol_exact",
        "timeframe_exact",
        "price_label_recall",
        "mean_matched_box_iou",
        "latency_ms",
        "mean_confidence",
    )
    for (engine, variant), group in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "engine": engine,
            "variant": variant,
            "samples": len(group),
            "successful": sum(item["status"] == "ok" for item in group),
            "failed": sum(item["status"] != "ok" for item in group),
        }
        for metric in metric_names:
            values = [item[metric] for item in group if item.get(metric) is not None]
            if values:
                summary[f"mean_{metric}"] = round(statistics.fmean(values), 6)
        summaries.append(summary)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Reviewed JSONL labels.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/ocr_benchmark"))
    parser.add_argument(
        "--engines",
        default="tesseract,paddleocr",
        help="Comma-separated: tesseract,paddleocr",
    )
    parser.add_argument(
        "--variants",
        default="original",
        help="Comma-separated: original,grayscale,clahe,adaptive_threshold,otsu_threshold",
    )
    args = parser.parse_args()

    samples = load_manifest(args.manifest)
    records = run_benchmark(
        samples,
        engines=[value.strip() for value in args.engines.split(",") if value.strip()],
        variants=[value.strip() for value in args.variants.split(",") if value.strip()],
    )
    summaries = summarize_records(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "records.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if records:
        columns = sorted({key for record in records for key in record})
        with (args.output_dir / "records.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
