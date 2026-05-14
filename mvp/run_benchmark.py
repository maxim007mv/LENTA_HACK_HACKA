from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WECHAT_MODEL_DIR = SCRIPT_DIR / "models" / "wechat_qrcode"


def maybe_add_local_pylibs(local_pylibs: Path) -> None:
    if local_pylibs.exists():
        sys.path.insert(0, str(local_pylibs))


@dataclass
class OCRItem:
    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1


@dataclass
class GroundTruthRow:
    raw: dict[str, str]
    frame_timestamp_ms: int
    bbox: tuple[int, int, int, int]


class FrameExtractor:
    def __init__(self, video_path: Path, cache_dir: Path) -> None:
        self.video_path = video_path
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ffmpeg_exe = ffmpeg.get_ffmpeg_exe()
        _, secs = ffmpeg.count_frames_and_secs(str(video_path))
        self.max_timestamp_ms = max(int(secs * 1000) - 50, 0)

    def extract(self, timestamp_ms: int) -> Image.Image:
        safe_ts = min(timestamp_ms, self.max_timestamp_ms)
        out_path = self.cache_dir / f"frame_{safe_ts}.png"
        if not out_path.exists():
            cmd = [
                self.ffmpeg_exe,
                "-y",
                "-i",
                str(self.video_path),
                "-ss",
                f"{safe_ts / 1000.0:.3f}",
                "-frames:v",
                "1",
                str(out_path),
            ]
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return Image.open(out_path).convert("RGB")


class OCRBackend:
    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR()
        self.tmp_dir = Path("tmp")
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def run(self, image: Image.Image, scale: int = 2) -> tuple[list[OCRItem], tuple[int, int]]:
        scaled = image.resize((image.width * scale, image.height * scale))
        tmp_path = self.tmp_dir / "mvp_ocr_input.png"
        scaled.save(tmp_path)
        raw_items, _ = self.engine(str(tmp_path))
        items: list[OCRItem] = []
        for box, text, score in raw_items or []:
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            items.append(
                OCRItem(
                    text=str(text).strip(),
                    score=float(score),
                    x1=min(xs),
                    y1=min(ys),
                    x2=max(xs),
                    y2=max(ys),
                )
            )
        return items, scaled.size


class WeChatQRBackend:
    def __init__(self, model_dir: Path, scale_factor: float = 1.0) -> None:
        self.model_dir = self._stage_models(model_dir)
        self.decoder = cv2.wechat_qrcode_WeChatQRCode(
            str(self.model_dir / "detect.prototxt"),
            str(self.model_dir / "detect.caffemodel"),
            str(self.model_dir / "sr.prototxt"),
            str(self.model_dir / "sr.caffemodel"),
        )
        self.decoder.setScaleFactor(scale_factor)

    @staticmethod
    def _stage_models(source_dir: Path) -> Path:
        # OpenCV WeChatQRCode on Windows is fragile with Unicode absolute paths.
        # Copy models into a short ASCII-only path under the repo before loading them.
        target_dir = Path("tmp/wechat_models_ascii")
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel"):
            src = source_dir / filename
            dst = target_dir / filename
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                shutil.copy2(src, dst)
        return target_dir

    def detect_and_decode(self, image: Image.Image) -> list[str]:
        variants: list[Image.Image] = [image]
        variants.append(image.resize((image.width * 2, image.height * 2)))
        padded = Image.new("RGB", (image.width + 40, image.height + 40), "white")
        padded.paste(image, (20, 20))
        variants.append(padded)

        results: list[str] = []
        for variant in variants:
            bgr = cv2.cvtColor(np.array(variant), cv2.COLOR_RGB2BGR)
            texts, _points = self.decoder.detectAndDecode(bgr)
            for text in texts or []:
                value = text.strip()
                if value and value not in results:
                    results.append(value)
        return results


def read_ground_truth(csv_path: Path) -> list[GroundTruthRow]:
    rows: list[GroundTruthRow] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ts = int(float((row.get("frame_timestamp") or "0").replace(",", ".")))
            bbox = tuple(
                int(float((row[key] or "0").replace(",", ".")))
                for key in ("x_min", "y_min", "x_max", "y_max")
            )
            rows.append(GroundTruthRow(raw=row, frame_timestamp_ms=ts, bbox=bbox))
    return rows


def rotate_upright(crop: Image.Image) -> Image.Image:
    if crop.width > crop.height:
        return crop.rotate(90, expand=True)
    return crop


def digits_only(value: str) -> str:
    return "".join(ch for ch in value if ch.isdigit())


def integer_part(value: str) -> str:
    digits = digits_only(value)
    if len(digits) >= 3:
        return digits[:-2]
    return digits


def parse_price_card(items: list[OCRItem], canvas_size: tuple[int, int]) -> str:
    _width, height = canvas_size
    candidates: list[tuple[float, float, OCRItem, str]] = []
    for item in items:
        d = digits_only(item.text)
        if 2 <= len(d) <= 4 and item.cy > height * 0.45:
            candidates.append((item.w * item.h, item.score, item, d))
    if not candidates:
        return ""

    _area, _score, main, digits = max(candidates, key=lambda entry: (entry[0], entry[1]))
    cents_candidates: list[tuple[float, float, str]] = []
    for item in items:
        d = digits_only(item.text)
        if len(d) == 2 and item.cx > main.cx and abs(item.cy - main.cy) < height * 0.18:
            cents_candidates.append((abs(item.cx - main.x2), -item.score, d))

    if cents_candidates:
        cents = sorted(cents_candidates, key=lambda entry: (entry[0], entry[1]))[0][2]
        return f"{int(digits)},{cents}"
    return digits


def parse_price_default(items: list[OCRItem], canvas_size: tuple[int, int], card_price: str) -> str:
    _width, height = canvas_size
    card_int = integer_part(card_price)
    best: tuple[float, float, str] | None = None

    for item in items:
        if "%" in item.text:
            continue
        d = digits_only(item.text)
        if 2 <= len(d) <= 4 and item.cy < height * 0.70 and d != card_int:
            area = item.w * item.h
            candidate = (area, item.score, d)
            if best is None or candidate > best:
                best = candidate

    return best[2] if best else ""


def parse_discount(items: list[OCRItem]) -> str:
    for item in sorted(items, key=lambda entry: (-entry.score, entry.y1)):
        if "%" in item.text:
            d = digits_only(item.text)
            if d:
                return f"-{int(d)}%"
    return ""


def parse_color(crop: Image.Image) -> str:
    upright = rotate_upright(crop)
    image = np.array(upright)
    lower_band = image[int(upright.height * 0.45) :, :]
    hsv = cv2.cvtColor(lower_band, cv2.COLOR_RGB2HSV)
    mask = hsv[:, :, 1] > 70
    if not mask.any():
        return ""
    hue = float(hsv[:, :, 0][mask].mean())
    return "yellow" if 20 <= hue <= 45 else "red"


def parse_qr_payload(payload: str) -> dict[str, str]:
    mapping = {
        "b": "qr_code_barcode",
        "barcode": "qr_code_barcode",
        "p1": "price1_qr",
        "price1": "price1_qr",
        "p2": "price2_qr",
        "price2": "price2_qr",
        "p3": "price3_qr",
        "price3": "price3_qr",
        "p4": "price4_qr",
        "price4": "price4_qr",
        "wL1C": "wholesale_level_1_count",
        "wL1P": "wholesale_level_1_price",
        "wL2C": "wholesale_level_2_count",
        "wL2P": "wholesale_level_2_price",
        "aP": "action_price_qr",
        "aC": "action_code_qr",
        "actionPrice": "action_price_qr",
        "actionCode": "action_code_qr",
    }
    result = {value: "" for value in mapping.values()}
    chunks = re.split(r"[;|&]", payload)
    for chunk in chunks:
        if "=" in chunk:
            key, value = chunk.split("=", 1)
        elif ":" in chunk:
            key, value = chunk.split(":", 1)
        else:
            continue
        key = key.strip()
        value = value.strip()
        field = mapping.get(key)
        if field and value:
            result[field] = value
    return result


def csv_columns() -> list[str]:
    return [
        "filename",
        "product_name",
        "price_default",
        "price_card",
        "price_discount",
        "barcode",
        "discount_amount",
        "id_sku",
        "print_datetime",
        "code",
        "additional_info",
        "color",
        "special_symbols",
        "frame_timestamp",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "qr_code_barcode",
        "price1_qr",
        "price2_qr",
        "price3_qr",
        "price4_qr",
        "wholesale_level_1_count",
        "wholesale_level_1_price",
        "wholesale_level_2_count",
        "wholesale_level_2_price",
        "action_price_qr",
        "action_code_qr",
    ]


def evaluate(predictions: list[dict[str, str]], gt_rows: list[GroundTruthRow], qr_success_count: int) -> dict[str, object]:
    assert len(predictions) == len(gt_rows)
    metrics: dict[str, dict[str, int]] = {
        "price_card_exact": {"correct": 0, "total": 0, "predicted_non_empty": 0, "gt_non_empty": 0, "correct_on_gt_non_empty": 0},
        "price_card_integer": {"correct": 0, "total": 0, "predicted_non_empty": 0, "gt_non_empty": 0, "correct_on_gt_non_empty": 0},
        "price_default_exact": {"correct": 0, "total": 0, "predicted_non_empty": 0, "gt_non_empty": 0, "correct_on_gt_non_empty": 0},
        "price_default_integer": {"correct": 0, "total": 0, "predicted_non_empty": 0, "gt_non_empty": 0, "correct_on_gt_non_empty": 0},
        "discount_exact": {"correct": 0, "total": 0, "predicted_non_empty": 0, "gt_non_empty": 0, "correct_on_gt_non_empty": 0},
        "color_exact": {"correct": 0, "total": 0, "predicted_non_empty": 0, "gt_non_empty": 0, "correct_on_gt_non_empty": 0},
        "qr_decode_exact": {"correct": 0, "total": 0, "predicted_non_empty": 0, "gt_non_empty": 0, "correct_on_gt_non_empty": 0},
    }

    def gt_has_value(value: str) -> bool:
        normalized = value.strip().lower()
        return normalized not in ("", "nan", "нет")

    for prediction, gt_row in zip(predictions, gt_rows):
        gt = gt_row.raw

        field_pairs = [
            ("price_card_exact", prediction["price_card"], gt["price_card"], False),
            ("price_card_integer", integer_part(prediction["price_card"]), integer_part(gt["price_card"]), False),
            ("price_default_exact", prediction["price_default"], gt["price_default"], False),
            ("price_default_integer", integer_part(prediction["price_default"]), integer_part(gt["price_default"]), False),
            ("discount_exact", prediction["discount_amount"], gt["discount_amount"], True),
            ("color_exact", prediction["color"], gt["color"], True),
            ("qr_decode_exact", prediction["qr_code_barcode"], gt["qr_code_barcode"], True),
        ]
        for metric_name, predicted_value, gt_value, special_gt_handling in field_pairs:
            metric = metrics[metric_name]
            metric["total"] += 1
            if predicted_value.strip():
                metric["predicted_non_empty"] += 1
            has_value = gt_has_value(gt_value) if special_gt_handling else bool(gt_value.strip())
            if has_value:
                metric["gt_non_empty"] += 1
                if predicted_value == gt_value:
                    metric["correct_on_gt_non_empty"] += 1
            if predicted_value == gt_value:
                metric["correct"] += 1

    return {
        "rows": len(predictions),
        "wechat_qr_success_count": qr_success_count,
        "wechat_qr_success_rate": round(qr_success_count / max(len(predictions), 1), 3),
        "metrics": {
            name: {
                "correct": values["correct"],
                "total": values["total"],
                "accuracy_all_rows": round(values["correct"] / max(values["total"], 1), 3),
                "predicted_non_empty": values["predicted_non_empty"],
                "gt_non_empty": values["gt_non_empty"],
                "accuracy_on_gt_non_empty": round(
                    values["correct_on_gt_non_empty"] / max(values["gt_non_empty"], 1),
                    3,
                ),
            }
            for name, values in metrics.items()
        },
    }


def build_prediction(
    gt_row: GroundTruthRow,
    crop: Image.Image,
    ocr_backend: OCRBackend,
    qr_backend: WeChatQRBackend,
) -> tuple[dict[str, str], bool]:
    upright = rotate_upright(crop)
    ocr_items, canvas_size = ocr_backend.run(upright, scale=2)

    qr_payloads: list[str] = []
    qr_payloads.extend(qr_backend.detect_and_decode(crop))
    qr_payloads.extend(qr_backend.detect_and_decode(upright))
    qr_payloads = list(dict.fromkeys(payload for payload in qr_payloads if payload))

    qr_fields = {
        "qr_code_barcode": "",
        "price1_qr": "",
        "price2_qr": "",
        "price3_qr": "",
        "price4_qr": "",
        "wholesale_level_1_count": "",
        "wholesale_level_1_price": "",
        "wholesale_level_2_count": "",
        "wholesale_level_2_price": "",
        "action_price_qr": "",
        "action_code_qr": "",
    }
    if qr_payloads:
        parsed = parse_qr_payload(qr_payloads[0])
        qr_fields.update(parsed)

    prediction = {column: "" for column in csv_columns()}
    prediction["filename"] = gt_row.raw["filename"]
    prediction["price_card"] = parse_price_card(ocr_items, canvas_size)
    prediction["price_default"] = parse_price_default(ocr_items, canvas_size, prediction["price_card"])
    prediction["discount_amount"] = parse_discount(ocr_items)
    prediction["color"] = parse_color(crop)
    prediction["frame_timestamp"] = gt_row.raw["frame_timestamp"]
    prediction["x_min"] = gt_row.raw["x_min"]
    prediction["y_min"] = gt_row.raw["y_min"]
    prediction["x_max"] = gt_row.raw["x_max"]
    prediction["y_max"] = gt_row.raw["y_max"]
    prediction.update(qr_fields)

    return prediction, bool(qr_payloads)


def write_predictions(predictions: Iterable[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns())
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction)


def write_markdown_report(summary: dict[str, object], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MVP Benchmark Report",
        "",
        f"- Rows: {summary['rows']}",
        f"- WeChat QR success count: {summary['wechat_qr_success_count']}",
        f"- WeChat QR success rate: {summary['wechat_qr_success_rate']}",
        "",
        "## Metrics",
        "",
    ]
    metrics: dict[str, dict[str, object]] = summary["metrics"]  # type: ignore[assignment]
    for name, values in metrics.items():
        lines.append(
            f"- {name}: all_rows={values['correct']}/{values['total']} ({values['accuracy_all_rows']}), "
            f"gt_non_empty={values['gt_non_empty']}, predicted_non_empty={values['predicted_non_empty']}, "
            f"accuracy_on_gt_non_empty={values['accuracy_on_gt_non_empty']}"
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal shelf label benchmark with WeChatQRCode + OCR.")
    parser.add_argument("--video", default="25_12-20.mp4")
    parser.add_argument("--ground-truth", default="25_12-20.csv")
    parser.add_argument("--out-dir", default="artifacts/mvp")
    parser.add_argument("--local-pylibs", default="tmp/pylibs")
    parser.add_argument("--wechat-model-dir", default=str(DEFAULT_WECHAT_MODEL_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    local_pylibs = Path(args.local_pylibs)
    maybe_add_local_pylibs(local_pylibs)

    video_path = Path(args.video)
    gt_path = Path(args.ground_truth)
    out_dir = Path(args.out_dir)
    wechat_model_dir = Path(args.wechat_model_dir)

    gt_rows = read_ground_truth(gt_path)
    frame_extractor = FrameExtractor(video_path, out_dir / "frames")
    ocr_backend = OCRBackend()
    qr_backend = WeChatQRBackend(wechat_model_dir)

    predictions: list[dict[str, str]] = []
    qr_success_count = 0

    for gt_row in gt_rows:
        frame = frame_extractor.extract(gt_row.frame_timestamp_ms)
        crop = frame.crop(gt_row.bbox)
        prediction, qr_success = build_prediction(gt_row, crop, ocr_backend, qr_backend)
        predictions.append(prediction)
        if qr_success:
            qr_success_count += 1

    summary = evaluate(predictions, gt_rows, qr_success_count)

    write_predictions(predictions, out_dir / "predictions.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown_report(summary, out_dir / "report.md")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
