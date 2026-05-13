from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import site
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_ROOT = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "LentaTechMLCache"
)
CACHE_ROOT = Path(os.getenv("ML_SERVICE_CACHE_DIR", str(DEFAULT_CACHE_ROOT)))
for subdir in ("ultralytics", "paddlex", "huggingface", "torch", "models"):
    (CACHE_ROOT / subdir).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_ROOT / "ultralytics"))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(CACHE_ROOT / "paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))

DLL_SEARCH_DIRS: List[Path] = []
for base in site.getsitepackages() + [site.getusersitepackages()]:
    site_base = Path(base)
    for relative in (
        "paddle/libs",
        "nvidia/cublas/bin",
        "nvidia/cuda_runtime/bin",
        "nvidia/cudnn/bin",
        "nvidia/cufft/bin",
        "nvidia/curand/bin",
        "nvidia/cusolver/bin",
        "nvidia/cusparse/bin",
        "nvidia/nvjitlink/bin",
    ):
        candidate = site_base / relative
        if candidate.exists():
            DLL_SEARCH_DIRS.append(candidate)
for directory in reversed(DLL_SEARCH_DIRS):
    os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
DLL_DIRECTORY_HANDLES: List[Any] = []
if hasattr(os, "add_dll_directory"):
    for directory in DLL_SEARCH_DIRS:
        try:
            DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))
        except OSError:
            pass

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

try:
    import cv2
except Exception:
    cv2 = None

try:
    YOLO = None
except Exception:
    YOLO = None

try:
    from pyzbar.pyzbar import ZBarSymbol, decode as pyzbar_decode
except Exception:
    ZBarSymbol = None
    pyzbar_decode = None

try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None

try:
    import uvicorn
except Exception:
    uvicorn = None


CSV_COLUMNS = [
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

QR_FIELDS = [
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

META_FIELDS = {"filename", "frame_timestamp", "x_min", "y_min", "x_max", "y_max"}


def default_yolo_device() -> str:
    return os.getenv("YOLO_DEVICE_FALLBACK", "cuda:0")


@dataclass
class ServiceConfig:
    model_path: str = os.getenv("YOLO_MODEL_PATH", str(CACHE_ROOT / "models" / "yolov8n.pt"))
    yolo_conf: float = float(os.getenv("YOLO_CONF", "0.25"))
    yolo_iou: float = float(os.getenv("YOLO_IOU", "0.45"))
    yolo_imgsz: int = int(os.getenv("YOLO_IMGSZ", "1280"))
    yolo_device: str = os.getenv("YOLO_DEVICE", default_yolo_device())
    yolo_classes: List[int] = field(
        default_factory=lambda: [
            int(part.strip())
            for part in os.getenv("YOLO_CLASSES", "").split(",")
            if part.strip()
        ]
    )
    ocr_lang: str = os.getenv("PADDLE_OCR_LANG", "ru")
    ocr_device: str = os.getenv("PADDLE_DEVICE", "cpu")
    ocr_engine: str = os.getenv("PADDLE_ENGINE", "")
    ocr_version: str = os.getenv("PADDLE_OCR_VERSION", "")
    ocr_det_model_name: str = os.getenv("PADDLE_OCR_DET_MODEL_NAME", "")
    ocr_rec_model_name: str = os.getenv("PADDLE_OCR_REC_MODEL_NAME", "")
    ocr_det_limit_side_len: int = int(os.getenv("PADDLE_OCR_DET_LIMIT_SIDE_LEN", "960"))
    ocr_use_angle_cls: bool = os.getenv("PADDLE_OCR_USE_ANGLE_CLS", "false").lower() not in {"0", "false", "no"}
    min_box_area_ratio: float = float(os.getenv("PRICE_TAG_MIN_AREA_RATIO", "0.0015"))
    max_box_area_ratio: float = float(os.getenv("PRICE_TAG_MAX_AREA_RATIO", "0.2"))
    heuristic_limit: int = int(os.getenv("PRICE_TAG_HEURISTIC_LIMIT", "6"))
    allow_heuristic_fallback: bool = os.getenv("ALLOW_HEURISTIC_FALLBACK", "true").lower() not in {"0", "false", "no"}
    qr_detect_multi: bool = os.getenv("QR_DETECT_MULTI", "true").lower() not in {"0", "false", "no"}
    wechat_prototxt: str = os.getenv("WECHAT_QR_DETECT_PROTO", "")
    wechat_model: str = os.getenv("WECHAT_QR_DETECT_MODEL", "")
    wechat_sr_prototxt: str = os.getenv("WECHAT_QR_SR_PROTO", "")
    wechat_sr_model: str = os.getenv("WECHAT_QR_SR_MODEL", "")
    sample_fps: float = float(os.getenv("VIDEO_SAMPLE_FPS", "1.0"))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def sanitize_text(text: Any) -> str:
    if text is None:
        return ""
    return normalize_spaces(str(text))


def string_or_net(value: Any) -> str:
    if value is None:
        return "нет"
    text = sanitize_text(value)
    return text if text else "нет"


def format_bbox_value(value: float) -> str:
    return f"{float(value):.1f}"


def format_ocr_price(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def format_qr_price(value: float) -> str:
    return f"{value:.2f}"


def price_to_float(text: str) -> Optional[float]:
    cleaned = sanitize_text(text)
    if not cleaned or cleaned == "нет":
        return None
    cleaned = cleaned.replace(" ", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def make_empty_record(filename: str = "нет", frame_timestamp: str = "нет", bbox: Optional[Tuple[float, float, float, float]] = None) -> Dict[str, str]:
    record = {column: "нет" for column in CSV_COLUMNS}
    record["filename"] = string_or_net(filename)
    record["frame_timestamp"] = string_or_net(frame_timestamp)
    if bbox is not None:
        x_min, y_min, x_max, y_max = bbox
        record["x_min"] = format_bbox_value(x_min)
        record["y_min"] = format_bbox_value(y_min)
        record["x_max"] = format_bbox_value(x_max)
        record["y_max"] = format_bbox_value(y_max)
    return record


def non_max_suppression(boxes: Sequence[Tuple[float, float, float, float]], scores: Sequence[float], iou_threshold: float = 0.5) -> List[int]:
    if not boxes:
        return []
    boxes_np = np.array(boxes, dtype=np.float32)
    scores_np = np.array(scores, dtype=np.float32)
    x1 = boxes_np[:, 0]
    y1 = boxes_np[:, 1]
    x2 = boxes_np[:, 2]
    y2 = boxes_np[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores_np.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        xx1 = np.maximum(x1[idx], x1[order[1:]])
        yy1 = np.maximum(y1[idx], y1[order[1:]])
        xx2 = np.minimum(x2[idx], x2[order[1:]])
        yy2 = np.minimum(y2[idx], y2[order[1:]])
        width = np.maximum(0.0, xx2 - xx1 + 1)
        height = np.maximum(0.0, yy2 - yy1 + 1)
        intersection = width * height
        union = areas[idx] + areas[order[1:]] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        remaining = np.where(overlap <= iou_threshold)[0]
        order = order[remaining + 1]
    return keep


def filled_fields_count(record: Dict[str, str]) -> int:
    return sum(1 for key, value in record.items() if key not in META_FIELDS and sanitize_text(value) not in {"", "нет"})


def dedupe_key(record: Dict[str, str]) -> str:
    barcode = sanitize_text(record.get("barcode"))
    if barcode and barcode != "нет":
        return f"barcode:{barcode}"
    qr_barcode = sanitize_text(record.get("qr_code_barcode"))
    if qr_barcode and qr_barcode != "нет":
        return f"qr:{qr_barcode}"
    box = "|".join(record.get(key, "нет") for key in ("frame_timestamp", "x_min", "y_min", "x_max", "y_max"))
    return f"box:{box}"


def merge_records(preferred: Dict[str, str], candidate: Dict[str, str]) -> Dict[str, str]:
    if filled_fields_count(candidate) > filled_fields_count(preferred):
        base = dict(candidate)
        fallback = preferred
    else:
        base = dict(preferred)
        fallback = candidate
    for column in CSV_COLUMNS:
        if sanitize_text(base.get(column)) in {"", "нет"} and sanitize_text(fallback.get(column)) not in {"", "нет"}:
            base[column] = fallback[column]
    return base


def rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
    if cv2 is None or angle % 360 == 0:
        return image
    normalized = angle % 360
    if normalized == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if normalized == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if normalized == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"unsupported rotation angle: {angle}")


class LabelParser:
    price_pattern = re.compile(r"(?<!\d)(\d{1,5}(?:[.,]\d{2})|\d{3,7})(?!\d)")
    discount_pattern = re.compile(r"-\s?\d{1,3}%")
    barcode_pattern = re.compile(r"\b\d{8,14}\b")
    id_pattern = re.compile(r"\b\d{9,13}\b")
    datetime_pattern = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\s+\d{1,2}:\d{2}\b")
    code_pattern = re.compile(r"\b(?=[0-9A-ZА-Я _-]*\d)(?=[0-9A-ZА-Я _-]*[_-])[0-9A-ZА-Я]+(?:[ _-][0-9A-ZА-Я]+)+\b", re.IGNORECASE)

    def parse(
        self,
        crop: np.ndarray,
        filename: str,
        frame_timestamp: str,
        bbox: Tuple[float, float, float, float],
        ocr_lines: List[Dict[str, Any]],
        qr_entries: List[Dict[str, str]],
    ) -> Dict[str, str]:
        record = make_empty_record(filename=filename, frame_timestamp=frame_timestamp, bbox=bbox)
        qr_map = self.parse_qr_entries(qr_entries)
        for key, value in qr_map.items():
            record[key] = value

        record["color"] = self.infer_color(crop)

        texts = [line["text"] for line in ocr_lines if sanitize_text(line.get("text"))]
        merged_text = " ".join(texts)

        record["discount_amount"] = self.extract_discount(texts)
        record["print_datetime"] = self.extract_print_datetime(merged_text)
        record["product_name"] = self.extract_product_name(ocr_lines, crop.shape[0])
        record["additional_info"] = self.extract_additional_info(ocr_lines, record["product_name"])
        record["special_symbols"] = self.extract_special_symbols(texts)
        record["code"] = self.extract_code(texts)

        price_candidates = self.extract_price_candidates(ocr_lines)
        self.assign_prices(record, price_candidates)

        barcode_candidates = self.extract_barcode_candidates(ocr_lines, record["qr_code_barcode"])
        if barcode_candidates:
            record["barcode"] = barcode_candidates[0]
        elif record["qr_code_barcode"] != "нет":
            record["barcode"] = record["qr_code_barcode"]

        record["id_sku"] = self.extract_id_sku(ocr_lines, record["barcode"])

        self.fill_from_qr(record)
        self.derive_discount(record)
        return record

    def infer_color(self, crop: np.ndarray) -> str:
        if cv2 is None or crop is None or crop.size == 0:
            return "нет"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        vivid = (sat > 45) & (val > 50)
        red = (((hue <= 12) | (hue >= 168)) & vivid).mean()
        yellow = ((hue >= 15) & (hue <= 40) & vivid).mean()
        white = ((sat < 35) & (val > 180)).mean()
        black = (val < 55).mean()
        scores = {"red": red, "yellow": yellow, "white": white, "black": black}
        best_color, best_score = max(scores.items(), key=lambda item: item[1])
        if best_score < 0.06:
            return "нет"
        return best_color

    def extract_discount(self, texts: Sequence[str]) -> str:
        for text in texts:
            match = self.discount_pattern.search(text.replace(" ", ""))
            if match:
                return match.group(0).replace(" ", "")
        return "нет"

    def extract_print_datetime(self, text: str) -> str:
        match = self.datetime_pattern.search(text)
        if match:
            return normalize_spaces(match.group(0))
        compact = re.sub(r"(\d{2}\.\d{2}\.\d{4})\s+(\d:\d{2})", r"\1 \2", text)
        match = self.datetime_pattern.search(compact)
        return normalize_spaces(match.group(0)) if match else "нет"

    def extract_product_name(self, ocr_lines: List[Dict[str, Any]], crop_height: int) -> str:
        candidates: List[Tuple[float, Dict[str, Any]]] = []
        for line in ocr_lines:
            text = sanitize_text(line.get("text"))
            if not text:
                continue
            if self.discount_pattern.search(text.replace(" ", "")):
                continue
            if self.datetime_pattern.search(text):
                continue
            if self.barcode_pattern.fullmatch(text.replace(" ", "")):
                continue
            if self.is_price_like(text):
                continue
            alpha_count = sum(ch.isalpha() for ch in text)
            if alpha_count < 3:
                continue
            cy = float(line["cy"])
            top_bias = max(0.0, 1.0 - cy / max(float(crop_height), 1.0))
            score = float(line["height"]) * 2.5 + float(line["area"]) / 4000.0 + top_bias * 25.0
            candidates.append((score, line))
        if not candidates:
            return "нет"
        candidates.sort(key=lambda item: item[0], reverse=True)
        anchor = candidates[0][1]
        anchor_y = float(anchor["cy"])
        anchor_h = float(anchor["height"])
        selected: List[Dict[str, Any]] = []
        for _, line in sorted(candidates[:8], key=lambda item: float(item[1]["y_min"])):
            cy = float(line["cy"])
            if cy > crop_height * 0.62:
                continue
            if abs(cy - anchor_y) <= anchor_h * 2.5 or cy < anchor_y + anchor_h * 1.8:
                selected.append(line)
        selected = sorted(selected, key=lambda item: (float(item["y_min"]), float(item["x_min"])))
        texts: List[str] = []
        for line in selected:
            text = sanitize_text(line["text"])
            if text and text not in texts:
                texts.append(text)
            if len(" ".join(texts)) >= 120:
                break
        return " ".join(texts) if texts else sanitize_text(anchor["text"]) or "нет"

    def extract_additional_info(self, ocr_lines: List[Dict[str, Any]], product_name: str) -> str:
        name_parts = {part.lower() for part in re.split(r"\s+", product_name) if part}
        info_candidates: List[str] = []
        known_markers = {
            "сухое",
            "полусухое",
            "полусладкое",
            "сладкое",
            "брют",
            "экстра",
            "розовое",
            "розовый",
            "белое",
            "белый",
            "красное",
            "красный",
            "сух.",
            "номер на весах",
        }
        for line in ocr_lines:
            text = sanitize_text(line.get("text"))
            if not text:
                continue
            low = text.lower()
            if low in {"ш", "щ"}:
                continue
            if any(token in known_markers for token in re.split(r"[ ,;/]+", low)):
                if text not in info_candidates:
                    info_candidates.append(text)
                continue
            if self.is_price_like(text) or self.discount_pattern.search(text.replace(" ", "")):
                continue
            if self.datetime_pattern.search(text) or self.barcode_pattern.fullmatch(low.replace(" ", "")):
                continue
            alpha_count = sum(ch.isalpha() for ch in text)
            if 2 <= alpha_count <= 20 and len(text) <= 40:
                overlap = sum(1 for part in re.split(r"\s+", low) if part in name_parts)
                if overlap * 2 < max(len(re.split(r"\s+", low)), 1):
                    if text not in info_candidates:
                        info_candidates.append(text)
        return ", ".join(info_candidates[:3]) if info_candidates else "нет"

    def extract_special_symbols(self, texts: Sequence[str]) -> str:
        symbols: List[str] = []
        for text in texts:
            normalized = sanitize_text(text)
            if normalized.upper() == "Ш":
                symbols.append("Ш")
            if "номер на весах" in normalized.lower():
                symbols.append("номер на весах")
        if not symbols:
            return "нет"
        unique = []
        for symbol in symbols:
            if symbol not in unique:
                unique.append(symbol)
        return ", ".join(unique)

    def extract_code(self, texts: Sequence[str]) -> str:
        for text in texts:
            match = self.code_pattern.search(text)
            if match:
                candidate = normalize_spaces(match.group(0))
                if not self.is_price_like(candidate) and not self.barcode_pattern.fullmatch(candidate.replace(" ", "")):
                    return candidate
        return "нет"

    def normalize_price_token(self, token: str) -> Optional[Tuple[float, str]]:
        cleaned = sanitize_text(token).replace(" ", "")
        if not cleaned:
            return None
        cleaned = cleaned.replace("О", "0").replace("O", "0").replace("o", "0")
        if re.fullmatch(r"\d+", cleaned):
            if len(cleaned) <= 4:
                value = float(cleaned)
            elif len(cleaned) <= 7:
                value = float(f"{cleaned[:-2]}.{cleaned[-2:]}")
            else:
                return None
            return value, format_ocr_price(value)
        cleaned = cleaned.replace(".", ",")
        try:
            value = float(cleaned.replace(",", "."))
        except ValueError:
            return None
        if value <= 0 or value > 100000:
            return None
        return value, format_ocr_price(value)

    def is_price_like(self, text: str) -> bool:
        if not text:
            return False
        for token in self.price_pattern.findall(text):
            normalized = self.normalize_price_token(token)
            if normalized is not None:
                return True
        return False

    def extract_price_candidates(self, ocr_lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        crop_height = max((float(line["y_max"]) for line in ocr_lines), default=1.0)
        integer_boxes: List[Dict[str, Any]] = []
        for index, line in enumerate(ocr_lines):
            text = sanitize_text(line.get("text"))
            if not text:
                continue
            compact = text.replace(" ", "")
            if re.fullmatch(r"\d{2,4}", compact):
                integer_boxes.append(
                    {
                        "idx": index,
                        "raw": compact,
                        "x_min": float(line["x_min"]),
                        "x_max": float(line["x_max"]),
                        "y_min": float(line["y_min"]),
                        "y_max": float(line["y_max"]),
                        "width": float(line["width"]),
                        "height": float(line["height"]),
                        "area": float(line["height"]) * float(line["width"]),
                        "cx": float(line["cx"]),
                        "cy": float(line["cy"]),
                    }
                )
        used_integer_indexes = set()
        for box in sorted(integer_boxes, key=lambda item: item["area"], reverse=True):
            if len(box["raw"]) not in {2, 3, 4}:
                continue
            companions = [
                candidate
                for candidate in integer_boxes
                if candidate["idx"] != box["idx"]
                and len(candidate["raw"]) == 2
                and candidate["cx"] > box["cx"]
                and candidate["x_min"] >= box["x_min"] + box["width"] * 0.32
                and candidate["x_min"] <= box["x_max"] + box["width"] * 0.45
                and abs(candidate["cy"] - box["cy"]) <= box["height"] * 0.8
                and candidate["height"] <= box["height"] * 0.8
            ]
            if not companions:
                continue
            companion = min(companions, key=lambda item: (abs(item["cy"] - box["cy"]), item["x_min"]))
            value = float(f"{int(box['raw'])}.{companion['raw']}")
            candidates.append(
                {
                    "value": value,
                    "formatted": format_ocr_price(value),
                    "size": box["area"] * 1.2,
                    "height": box["height"],
                    "cy": box["cy"],
                }
            )
            used_integer_indexes.add(box["idx"])
            used_integer_indexes.add(companion["idx"])
        for line in ocr_lines:
            text = sanitize_text(line.get("text"))
            if not text:
                continue
            matches = self.price_pattern.findall(text)
            for token in matches:
                if re.fullmatch(r"\d{2,4}", token.replace(" ", "")):
                    line_index = ocr_lines.index(line)
                    if line_index in used_integer_indexes:
                        continue
                    if len(token.replace(" ", "")) == 4 and float(line["cy"]) > crop_height * 0.82 and float(line["height"]) < crop_height * 0.12:
                        continue
                normalized = self.normalize_price_token(token)
                if normalized is None:
                    continue
                value, formatted = normalized
                candidates.append(
                    {
                        "value": value,
                        "formatted": formatted,
                        "size": float(line["height"]) * float(line["width"]),
                        "height": float(line["height"]),
                        "cy": float(line["cy"]),
                    }
                )
        candidates.sort(key=lambda item: (item["size"], item["height"]), reverse=True)
        unique: List[Dict[str, Any]] = []
        seen_values: List[float] = []
        for candidate in candidates:
            if any(abs(candidate["value"] - seen) < 0.01 for seen in seen_values):
                continue
            seen_values.append(candidate["value"])
            unique.append(candidate)
        return unique

    def assign_prices(self, record: Dict[str, str], candidates: List[Dict[str, Any]]) -> None:
        if not candidates:
            return
        record["price_card"] = candidates[0]["formatted"]
        if len(candidates) > 1:
            record["price_default"] = candidates[1]["formatted"]
        if len(candidates) > 2:
            record["price_discount"] = candidates[2]["formatted"]
        if len(candidates) == 1:
            record["price_default"] = candidates[0]["formatted"]

    def extract_barcode_candidates(self, ocr_lines: List[Dict[str, Any]], qr_barcode: str) -> List[str]:
        qr_value = sanitize_text(qr_barcode)
        candidates: List[Tuple[float, str]] = []
        for line in ocr_lines:
            text = sanitize_text(line.get("text"))
            if not text:
                continue
            for match in self.barcode_pattern.findall(text.replace(" ", "")):
                score = float(line["y_min"]) + float(line["height"]) * 0.25
                if match == qr_value:
                    score += 100000
                candidates.append((score, match))
        candidates.sort(reverse=True)
        ordered: List[str] = []
        for _, barcode in candidates:
            if barcode not in ordered:
                ordered.append(barcode)
        return ordered

    def extract_id_sku(self, ocr_lines: List[Dict[str, Any]], barcode: str) -> str:
        barcode_value = sanitize_text(barcode)
        candidates: List[Tuple[float, str]] = []
        for line in ocr_lines:
            text = sanitize_text(line.get("text"))
            if not text:
                continue
            for match in self.id_pattern.findall(text.replace(" ", "")):
                if match == barcode_value:
                    continue
                score = (1.0 / max(float(line["x_min"]) + 1.0, 1.0)) * 10000.0 + float(line["y_min"])
                candidates.append((score, match))
        candidates.sort(reverse=True)
        for _, candidate in candidates:
            return candidate
        return "нет"

    def fill_from_qr(self, record: Dict[str, str]) -> None:
        if record["barcode"] == "нет" and record["qr_code_barcode"] != "нет":
            record["barcode"] = record["qr_code_barcode"]
        if record["price_default"] == "нет":
            for key in ("price1_qr", "price2_qr", "price3_qr", "price4_qr"):
                if record[key] != "нет":
                    record["price_default"] = record[key].replace(".", ",")
                    break
        if record["price_card"] == "нет":
            for key in ("price4_qr", "action_price_qr", "price2_qr", "price1_qr"):
                if record[key] != "нет":
                    record["price_card"] = record[key].replace(".", ",")
                    break
        if record["price_discount"] == "нет" and record["action_price_qr"] != "нет":
            record["price_discount"] = record["action_price_qr"].replace(".", ",")
        if record["code"] == "нет" and record["action_code_qr"] != "нет":
            record["code"] = record["action_code_qr"]

    def derive_discount(self, record: Dict[str, str]) -> None:
        if record["discount_amount"] != "нет":
            return
        default_price = price_to_float(record["price_default"])
        card_price = price_to_float(record["price_card"])
        if not default_price or not card_price or default_price <= 0 or card_price >= default_price:
            return
        discount = round((1.0 - card_price / default_price) * 100.0)
        if 1 <= discount <= 99:
            record["discount_amount"] = f"-{discount}%"

    def parse_qr_entries(self, qr_entries: List[Dict[str, str]]) -> Dict[str, str]:
        result = {field: "нет" for field in QR_FIELDS}
        for entry in qr_entries:
            payload = sanitize_text(entry.get("data"))
            if not payload:
                continue
            parsed = self.parse_single_qr_payload(payload)
            for key, value in parsed.items():
                if result.get(key, "нет") == "нет" and value != "нет":
                    result[key] = value
            if result["qr_code_barcode"] == "нет" and sanitize_text(entry.get("type")).upper() != "QRCODE":
                barcode = self.extract_first_barcode(payload)
                if barcode != "нет":
                    result["qr_code_barcode"] = barcode
        return result

    def extract_first_barcode(self, payload: str) -> str:
        matches = self.barcode_pattern.findall(payload.replace(" ", ""))
        return matches[0] if matches else "нет"

    def parse_single_qr_payload(self, payload: str) -> Dict[str, str]:
        result = {field: "нет" for field in QR_FIELDS}
        structured = self.parse_structured_payload(payload)
        if structured:
            self.fill_qr_from_structured(result, structured)
        if result["qr_code_barcode"] == "нет":
            barcode = self.extract_first_barcode(payload)
            if barcode != "нет":
                result["qr_code_barcode"] = barcode
        prices = [
            format_qr_price(value)
            for value in self.extract_price_values(payload)
        ]
        for field_name, price in zip(["price1_qr", "price2_qr", "price3_qr", "price4_qr"], prices[:4]):
            if result[field_name] == "нет":
                result[field_name] = price
        trailing_prices = prices[4:]
        if trailing_prices and result["action_price_qr"] == "нет":
            result["action_price_qr"] = trailing_prices[0]

        standalone_ints = self.extract_small_integers(payload)
        if standalone_ints and result["wholesale_level_1_count"] == "нет":
            result["wholesale_level_1_count"] = standalone_ints[0]
        if len(standalone_ints) > 1 and result["wholesale_level_2_count"] == "нет":
            result["wholesale_level_2_count"] = standalone_ints[1]
        if len(trailing_prices) > 1 and result["wholesale_level_1_price"] == "нет":
            result["wholesale_level_1_price"] = trailing_prices[1]
        if len(trailing_prices) > 2 and result["wholesale_level_2_price"] == "нет":
            result["wholesale_level_2_price"] = trailing_prices[2]

        action_code = self.extract_action_code(payload)
        if action_code != "нет" and result["action_code_qr"] == "нет":
            result["action_code_qr"] = action_code
        return result

    def parse_structured_payload(self, payload: str) -> Dict[str, str]:
        payload = payload.strip()
        if not payload:
            return {}
        try:
            loaded = json.loads(payload)
            if isinstance(loaded, dict):
                return {str(key).strip().lower(): sanitize_text(value) for key, value in loaded.items()}
        except Exception:
            pass
        pairs: Dict[str, str] = {}
        for chunk in re.split(r"[;\n|]+", payload):
            if "=" in chunk:
                key, value = chunk.split("=", 1)
            elif ":" in chunk:
                key, value = chunk.split(":", 1)
            else:
                continue
            key = sanitize_text(key).lower()
            value = sanitize_text(value)
            if key and value:
                pairs[key] = value
        return pairs

    def fill_qr_from_structured(self, result: Dict[str, str], structured: Dict[str, str]) -> None:
        field_aliases = {
            "qr_code_barcode": {"barcode", "ean", "gtin", "product_code", "code", "qr_code_barcode"},
            "price1_qr": {"price1", "price_1", "base_price", "regular_price", "default_price", "price"},
            "price2_qr": {"price2", "price_2", "promo_price", "member_price", "card_price"},
            "price3_qr": {"price3", "price_3"},
            "price4_qr": {"price4", "price_4", "special_price", "action_price"},
            "wholesale_level_1_count": {"wholesale_level_1_count", "wholesale_count_1", "qty1", "quantity1"},
            "wholesale_level_1_price": {"wholesale_level_1_price", "wholesale_price_1"},
            "wholesale_level_2_count": {"wholesale_level_2_count", "wholesale_count_2", "qty2", "quantity2"},
            "wholesale_level_2_price": {"wholesale_level_2_price", "wholesale_price_2"},
            "action_price_qr": {"action_price_qr", "discount_price", "offer_price"},
            "action_code_qr": {"action_code_qr", "action_code", "promo_code"},
        }
        for field_name, aliases in field_aliases.items():
            for alias in aliases:
                if alias not in structured:
                    continue
                raw_value = structured[alias]
                if field_name.endswith("_price_qr") or field_name.startswith("price"):
                    normalized = self.normalize_qr_price(raw_value)
                    if normalized != "нет":
                        result[field_name] = normalized
                        break
                elif field_name.endswith("_count"):
                    digits = re.findall(r"\d+", raw_value)
                    if digits:
                        result[field_name] = digits[0]
                        break
                else:
                    cleaned = sanitize_text(raw_value)
                    if cleaned:
                        result[field_name] = cleaned
                        break

    def normalize_qr_price(self, raw_value: str) -> str:
        match = re.search(r"\d+(?:[.,]\d{2})", raw_value.replace(" ", ""))
        if not match:
            return "нет"
        return format_qr_price(float(match.group(0).replace(",", ".")))

    def extract_price_values(self, payload: str) -> List[float]:
        values: List[float] = []
        for token in re.findall(r"\d+(?:[.,]\d{2})", payload.replace(" ", "")):
            try:
                value = float(token.replace(",", "."))
            except ValueError:
                continue
            if 0 < value < 100000:
                values.append(value)
        unique: List[float] = []
        for value in values:
            if not any(abs(value - seen) < 0.01 for seen in unique):
                unique.append(value)
        return unique

    def extract_small_integers(self, payload: str) -> List[str]:
        numbers = []
        for token in re.findall(r"(?<![\d.,])\d{1,4}(?![\d.,])", payload):
            if 1 <= int(token) <= 9999:
                numbers.append(token)
        unique: List[str] = []
        for token in numbers:
            if token not in unique:
                unique.append(token)
        return unique

    def extract_action_code(self, payload: str) -> str:
        match = re.search(r"\b[0-9A-ZА-Я]{2,}(?:[ _-][0-9A-ZА-Я]+)+\b", payload, re.IGNORECASE)
        if not match:
            return "нет"
        candidate = normalize_spaces(match.group(0))
        return candidate if not self.barcode_pattern.fullmatch(candidate.replace(" ", "")) else "нет"


class PriceTagService:
    def __init__(self, config: Optional[ServiceConfig] = None) -> None:
        self.config = config or ServiceConfig()
        self.parser = LabelParser()
        self._detector = None
        self._detector_error: Optional[str] = None
        self._ocr = None
        self._ocr_error: Optional[str] = None
        self._wechat_qr = None
        self._wechat_qr_error: Optional[str] = None
        self._opencv_qr_detector = None

    def warmup(self) -> Dict[str, str]:
        detector = self.load_detector()
        ocr = self.load_ocr()
        return {
            "status": "ok" if ocr is not None else "error",
            "detector": "ready" if detector is not None else string_or_net(self._detector_error),
            "ocr": "ready" if ocr is not None else string_or_net(self._ocr_error),
        }

    def require_cv2(self) -> None:
        if cv2 is None:
            raise RuntimeError("opencv-python-headless не установлен")

    def load_detector(self) -> Any:
        if self._detector is not None or self._detector_error is not None:
            return self._detector
        try:
            global YOLO
            if YOLO is None:
                from ultralytics import YOLO as YOLOClass

                YOLO = YOLOClass
            self._detector = YOLO(self.config.model_path)
            return self._detector
        except Exception as exc:
            self._detector_error = f"{type(exc).__name__}: {exc}"
            return None

    def load_ocr(self) -> Any:
        if self._ocr is not None or self._ocr_error is not None:
            return self._ocr
        if PaddleOCR is None:
            self._ocr_error = "paddleocr не установлен"
            return None
        try:
            ocr_kwargs = dict(
                lang=self.config.ocr_lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=self.config.ocr_use_angle_cls,
                text_det_limit_side_len=self.config.ocr_det_limit_side_len,
                device=self.config.ocr_device,
                enable_mkldnn=False,
            )
            if self.config.ocr_engine:
                ocr_kwargs["engine"] = self.config.ocr_engine
            if self.config.ocr_version:
                ocr_kwargs["ocr_version"] = self.config.ocr_version
            if self.config.ocr_det_model_name:
                ocr_kwargs["text_detection_model_name"] = self.config.ocr_det_model_name
            if self.config.ocr_rec_model_name:
                ocr_kwargs["text_recognition_model_name"] = self.config.ocr_rec_model_name
            self._ocr = PaddleOCR(
                **ocr_kwargs,
            )
            return self._ocr
        except Exception as exc:
            self._ocr_error = f"{type(exc).__name__}: {exc}"
            return None

    def load_wechat_qr(self) -> Any:
        if self._wechat_qr is not None or self._wechat_qr_error is not None:
            return self._wechat_qr
        if cv2 is None or not hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
            self._wechat_qr_error = "wechat_qrcode недоступен в opencv"
            return None
        paths = [
            self.config.wechat_prototxt,
            self.config.wechat_model,
            self.config.wechat_sr_prototxt,
            self.config.wechat_sr_model,
        ]
        if not all(paths) or not all(Path(path).exists() for path in paths):
            self._wechat_qr_error = "не заданы файлы модели WeChatQRCode"
            return None
        try:
            self._wechat_qr = cv2.wechat_qrcode_WeChatQRCode(*paths)
            return self._wechat_qr
        except Exception as exc:
            self._wechat_qr_error = f"{type(exc).__name__}: {exc}"
            return None

    def get_qr_detector(self) -> Any:
        if self._opencv_qr_detector is None and cv2 is not None:
            self._opencv_qr_detector = cv2.QRCodeDetector()
        return self._opencv_qr_detector

    def decode_image(self, data: bytes) -> np.ndarray:
        self.require_cv2()
        image_array = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("не удалось декодировать изображение")
        return image

    def detect_price_tags(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], str]:
        boxes: List[Dict[str, Any]] = []
        source = "none"
        detector = self.load_detector()
        if detector is not None:
            boxes = self.detect_with_yolo(detector, image)
            if boxes:
                source = "yolo"
        if not boxes and self.config.allow_heuristic_fallback:
            boxes = self.detect_heuristic(image)
            if boxes:
                source = "heuristic"
        return boxes, source

    def detect_with_yolo(self, detector: Any, image: np.ndarray) -> List[Dict[str, Any]]:
        try:
            predictions = detector.predict(
                source=image,
                conf=self.config.yolo_conf,
                iou=self.config.yolo_iou,
                imgsz=self.config.yolo_imgsz,
                device=self.config.yolo_device,
                verbose=False,
            )
        except Exception as exc:
            self._detector_error = f"{type(exc).__name__}: {exc}"
            return []
        if not predictions:
            return []
        result = predictions[0]
        if not hasattr(result, "boxes") or result.boxes is None:
            return []
        model_names = getattr(detector, "names", {}) or getattr(result, "names", {}) or {}
        configured_classes = set(self.config.yolo_classes)
        relevant_classes = set(configured_classes)
        if not relevant_classes and model_names:
            for class_id, class_name in model_names.items():
                name = str(class_name).lower()
                if any(token in name for token in ("price", "tag", "label", "shelf")):
                    relevant_classes.add(int(class_id))
        rows: List[Dict[str, Any]] = []
        for box in result.boxes:
            cls_id = int(box.cls.item()) if hasattr(box, "cls") else -1
            if relevant_classes and cls_id not in relevant_classes:
                continue
            if not relevant_classes and model_names:
                continue
            xyxy = box.xyxy[0].tolist()
            confidence = float(box.conf.item()) if hasattr(box, "conf") else 0.0
            rows.append({"bbox": tuple(map(float, xyxy)), "confidence": confidence, "class_id": cls_id})
        return rows

    def detect_heuristic(self, image: np.ndarray) -> List[Dict[str, Any]]:
        self.require_cv2()
        original_height, original_width = image.shape[:2]
        scale = 1.0
        if max(original_width, original_height) > 1800:
            scale = 1800.0 / max(original_width, original_height)
            resized = cv2.resize(image, (int(original_width * scale), int(original_height * scale)), interpolation=cv2.INTER_AREA)
        else:
            resized = image
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 11)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        vivid = (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 70)
        red_mask = (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168)) & vivid).astype(np.uint8) * 255
        orange_mask = (((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 90))).astype(np.uint8) * 255
        yellow_mask = (((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 42)) & vivid).astype(np.uint8) * 255
        white_mask = ((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 180)).astype(np.uint8) * 255
        color_mask = cv2.bitwise_or(cv2.bitwise_or(red_mask, yellow_mask), white_mask)
        kernel_text = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))
        kernel_color = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9))
        kernel_orange_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel_orange_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 11))
        text_regions = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_text, iterations=2)
        color_regions = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel_color, iterations=2)
        orange_regions = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, kernel_orange_open, iterations=1)
        orange_regions = cv2.morphologyEx(orange_regions, cv2.MORPH_CLOSE, kernel_orange_close, iterations=1)
        merged = cv2.bitwise_or(text_regions, color_regions)
        merged = cv2.dilate(merged, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)), iterations=1)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        orange_contours, _ = cv2.findContours(orange_regions, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(resized.shape[0] * resized.shape[1])
        min_area = frame_area * self.config.min_box_area_ratio
        max_area = frame_area * self.config.max_box_area_ratio
        candidates: List[Dict[str, Any]] = []
        edge_map = cv2.Canny(blur, 70, 180)
        for contour in orange_contours:
            x, y, w, h = cv2.boundingRect(contour)
            orange_area = float(w * h)
            if orange_area < min_area * 0.25 or orange_area > max_area * 0.65:
                continue
            aspect = w / max(float(h), 1.0)
            if aspect < 0.12 or aspect > 1.6:
                continue
            x1 = max(int(x - 0.12 * w), 0)
            y1 = max(int(y - 0.08 * h), 0)
            x2 = min(int(x + 2.55 * w), resized.shape[1])
            y2 = min(int(y + 1.08 * h), resized.shape[0])
            if x2 <= x1 or y2 <= y1:
                continue
            roi_binary = binary[y1:y2, x1:x2]
            roi_edges = edge_map[y1:y2, x1:x2]
            roi_white = white_mask[y1:y2, x1:x2]
            roi_orange = orange_mask[y1:y2, x1:x2]
            if roi_binary.size == 0:
                continue
            text_density = float((roi_binary > 0).mean())
            edge_density = float((roi_edges > 0).mean())
            white_density = float((roi_white > 0).mean())
            orange_density = float((roi_orange > 0).mean())
            expanded_area = float((x2 - x1) * (y2 - y1))
            if expanded_area < min_area or expanded_area > max_area:
                continue
            if text_density < 0.03 or orange_density < 0.04:
                continue
            score = orange_density * 0.4 + text_density * 0.25 + edge_density * 0.2 + white_density * 0.15
            if score < 0.09:
                continue
            candidates.append(
                {
                    "bbox": (x1 / scale, y1 / scale, x2 / scale, y2 / scale),
                    "confidence": score + 0.1,
                    "class_id": -2,
                }
            )
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = float(w * h)
            if area < min_area or area > max_area:
                continue
            aspect = w / max(float(h), 1.0)
            if aspect < 1.1 or aspect > 10.0:
                continue
            roi_binary = binary[y:y + h, x:x + w]
            roi_edges = edge_map[y:y + h, x:x + w]
            roi_color = color_mask[y:y + h, x:x + w]
            if roi_binary.size == 0:
                continue
            text_density = float((roi_binary > 0).mean())
            edge_density = float((roi_edges > 0).mean())
            color_density = float((roi_color > 0).mean())
            contour_area = max(float(cv2.contourArea(contour)), 1.0)
            rectangularity = clamp(contour_area / area, 0.0, 1.0)
            if text_density < 0.03 or edge_density < 0.01:
                continue
            score = text_density * 0.35 + edge_density * 0.35 + color_density * 0.2 + rectangularity * 0.1
            if score < 0.08:
                continue
            x1 = x / scale
            y1 = y / scale
            x2 = (x + w) / scale
            y2 = (y + h) / scale
            candidates.append({"bbox": (x1, y1, x2, y2), "confidence": score, "class_id": -1})
        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        boxes = [candidate["bbox"] for candidate in candidates]
        scores = [candidate["confidence"] for candidate in candidates]
        keep = non_max_suppression(boxes, scores, iou_threshold=0.35)
        return [candidates[index] for index in keep[: self.config.heuristic_limit]]

    def crop_with_padding(self, image: np.ndarray, bbox: Tuple[float, float, float, float], pad_ratio: float = 0.03) -> np.ndarray:
        self.require_cv2()
        height, width = image.shape[:2]
        x_min, y_min, x_max, y_max = bbox
        pad_x = (x_max - x_min) * pad_ratio
        pad_y = (y_max - y_min) * pad_ratio
        left = int(clamp(x_min - pad_x, 0, width))
        top = int(clamp(y_min - pad_y, 0, height))
        right = int(clamp(x_max + pad_x, 0, width))
        bottom = int(clamp(y_max + pad_y, 0, height))
        return image[top:bottom, left:right].copy()

    def preprocess_for_ocr(self, crop: np.ndarray) -> np.ndarray:
        self.require_cv2()
        if crop.size == 0:
            return crop
        height, width = crop.shape[:2]
        scale = max(2.0, min(3.0, 1200.0 / max(float(width), 1.0)))
        enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(enlarged, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        merged = cv2.merge((enhanced_l, a_channel, b_channel))
        restored = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return restored

    def decode_qr_and_barcodes(self, crop: np.ndarray) -> List[Dict[str, str]]:
        self.require_cv2()
        decoded: List[Dict[str, str]] = []
        unique_values = set()
        for angle in (0,):
            rotated = rotate_image(crop, angle)
            qr_detector = self.get_qr_detector()
            if qr_detector is not None:
                try:
                    retval, decoded_info, _, _ = qr_detector.detectAndDecodeMulti(rotated)
                    if retval and decoded_info:
                        for data in decoded_info:
                            text = sanitize_text(data)
                            if text and text not in unique_values:
                                unique_values.add(text)
                                decoded.append({"type": "QRCODE", "data": text})
                except Exception:
                    pass
                try:
                    text, _, _ = qr_detector.detectAndDecode(rotated)
                    text = sanitize_text(text)
                    if text and text not in unique_values:
                        unique_values.add(text)
                        decoded.append({"type": "QRCODE", "data": text})
                except Exception:
                    pass
        if not decoded:
            for angle in (90, 270, 180):
                rotated = rotate_image(crop, angle)
                qr_detector = self.get_qr_detector()
                if qr_detector is not None:
                    try:
                        retval, decoded_info, _, _ = qr_detector.detectAndDecodeMulti(rotated)
                        if retval and decoded_info:
                            for data in decoded_info:
                                text = sanitize_text(data)
                                if text and text not in unique_values:
                                    unique_values.add(text)
                                    decoded.append({"type": "QRCODE", "data": text})
                    except Exception:
                        pass
                    try:
                        text, _, _ = qr_detector.detectAndDecode(rotated)
                        text = sanitize_text(text)
                        if text and text not in unique_values:
                            unique_values.add(text)
                            decoded.append({"type": "QRCODE", "data": text})
                    except Exception:
                        pass
        wechat_detector = self.load_wechat_qr()
        if wechat_detector is not None and not decoded:
            for angle in (0, 90):
                rotated = rotate_image(crop, angle)
                try:
                    texts, _ = wechat_detector.detectAndDecode(rotated)
                    for data in texts or []:
                        text = sanitize_text(data)
                        if text and text not in unique_values:
                            unique_values.add(text)
                            decoded.append({"type": "QRCODE", "data": text})
                except Exception:
                    pass
        if pyzbar_decode is not None and not decoded:
            for angle in (0, 90):
                rotated = rotate_image(crop, angle)
                try:
                    symbols = [ZBarSymbol.QRCODE, ZBarSymbol.EAN13, ZBarSymbol.CODE128, ZBarSymbol.EAN8] if ZBarSymbol is not None else None
                    for symbol in pyzbar_decode(rotated, symbols=symbols):
                        text = sanitize_text(symbol.data.decode("utf-8", errors="ignore"))
                        symbol_type = sanitize_text(getattr(symbol, "type", "BARCODE")).upper()
                        if text and text not in unique_values:
                            unique_values.add(text)
                            decoded.append({"type": symbol_type, "data": text})
                except Exception:
                    pass
        decoded.sort(key=lambda item: 0 if item["type"] == "QRCODE" else 1)
        return decoded

    def run_ocr(self, crop: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        ocr_engine = self.load_ocr()
        if ocr_engine is None or crop is None or crop.size == 0:
            return crop, []
        best_crop = crop
        best_lines: List[Dict[str, Any]] = []
        best_score = float("-inf")
        last_error: Optional[str] = None
        for angle in (0,):
            rotated = rotate_image(crop, angle)
            prepared = self.preprocess_for_ocr(rotated)
            try:
                raw_result = ocr_engine.predict(prepared, use_textline_orientation=self.config.ocr_use_angle_cls)
                lines = self.flatten_ocr_result(raw_result)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            score = self.score_ocr_lines(lines)
            if score > best_score:
                best_score = score
                best_crop = rotated
                best_lines = lines
        if best_lines:
            self._ocr_error = None
            return best_crop, best_lines
        for angle in (90, 270, 180):
            rotated = rotate_image(crop, angle)
            prepared = self.preprocess_for_ocr(rotated)
            try:
                raw_result = ocr_engine.predict(prepared, use_textline_orientation=self.config.ocr_use_angle_cls)
                lines = self.flatten_ocr_result(raw_result)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            score = self.score_ocr_lines(lines)
            if score > best_score:
                best_score = score
                best_crop = rotated
                best_lines = lines
        if best_lines:
            self._ocr_error = None
            return best_crop, best_lines
        if last_error is not None:
            self._ocr_error = last_error
        return crop, []

    def score_ocr_lines(self, lines: List[Dict[str, Any]]) -> float:
        if not lines:
            return float("-inf")
        return sum(float(line.get("score", 0.0)) * max(len(sanitize_text(line.get("text"))), 1) for line in lines)

    def flatten_ocr_result(self, raw_result: Any) -> List[Dict[str, Any]]:
        lines: List[Dict[str, Any]] = []
        if not raw_result:
            return lines
        if isinstance(raw_result, list) and raw_result and self.is_ocr_result_object(raw_result[0]):
            return self.flatten_ocr_result_objects(raw_result)
        blocks = raw_result
        if isinstance(blocks, list) and len(blocks) == 1 and isinstance(blocks[0], list):
            blocks = blocks[0]
        for entry in blocks:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            box = entry[0]
            value = entry[1]
            if not isinstance(box, (list, tuple)) or not isinstance(value, (list, tuple)) or not value:
                continue
            text = sanitize_text(value[0])
            score = float(value[1]) if len(value) > 1 else 0.0
            if not text:
                continue
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            x_min = min(xs)
            x_max = max(xs)
            y_min = min(ys)
            y_max = max(ys)
            lines.append(
                {
                    "text": text,
                    "score": score,
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max,
                    "width": x_max - x_min,
                    "height": y_max - y_min,
                    "area": (x_max - x_min) * (y_max - y_min),
                    "cx": (x_min + x_max) / 2.0,
                    "cy": (y_min + y_max) / 2.0,
                }
            )
        lines.sort(key=lambda item: (item["y_min"], item["x_min"]))
        return lines

    def is_ocr_result_object(self, value: Any) -> bool:
        return hasattr(value, "res") or hasattr(value, "json")

    def flatten_ocr_result_objects(self, raw_result: List[Any]) -> List[Dict[str, Any]]:
        lines: List[Dict[str, Any]] = []
        for entry in raw_result:
            payload = None
            if isinstance(entry, dict):
                payload = entry
            elif hasattr(entry, "res"):
                payload = entry.res
            elif hasattr(entry, "json"):
                try:
                    json_value = entry.json() if callable(entry.json) else entry.json
                    if isinstance(json_value, dict):
                        payload = json_value
                    elif isinstance(json_value, str):
                        payload = json.loads(json_value)
                except Exception:
                    payload = None
            elif hasattr(entry, "keys"):
                try:
                    payload = dict(entry)
                except Exception:
                    payload = None
            if not isinstance(payload, dict):
                continue
            polygons = payload.get("dt_polys") or payload.get("text_polys") or []
            texts = payload.get("rec_texts") or payload.get("texts") or []
            scores = payload.get("rec_scores") or payload.get("scores") or []
            for polygon, text, score in zip(polygons, texts, scores):
                if polygon is None or len(polygon) == 0:
                    continue
                text_value = sanitize_text(text)
                if not text_value:
                    continue
                xs = [float(point[0]) for point in polygon]
                ys = [float(point[1]) for point in polygon]
                x_min = min(xs)
                x_max = max(xs)
                y_min = min(ys)
                y_max = max(ys)
                lines.append(
                    {
                        "text": text_value,
                        "score": float(score),
                        "x_min": x_min,
                        "y_min": y_min,
                        "x_max": x_max,
                        "y_max": y_max,
                        "width": x_max - x_min,
                        "height": y_max - y_min,
                        "area": (x_max - x_min) * (y_max - y_min),
                        "cx": (x_min + x_max) / 2.0,
                        "cy": (y_min + y_max) / 2.0,
                    }
                )
        lines.sort(key=lambda item: (item["y_min"], item["x_min"]))
        return lines

    def predict_array(self, image: np.ndarray, filename: str = "нет", frame_timestamp: str = "нет") -> Dict[str, Any]:
        detections, source = self.detect_price_tags(image)
        records: List[Dict[str, str]] = []
        for detection in detections:
            bbox = tuple(float(value) for value in detection["bbox"])
            crop = self.crop_with_padding(image, bbox)
            qr_entries = self.decode_qr_and_barcodes(crop)
            text_crop, ocr_lines = self.run_ocr(crop)
            record = self.parser.parse(
                crop=text_crop,
                filename=filename,
                frame_timestamp=frame_timestamp,
                bbox=bbox,
                ocr_lines=ocr_lines,
                qr_entries=qr_entries,
            )
            records.append(record)
        diagnostics = {
            "detector_source": source,
            "detector_error": self._detector_error or "нет",
            "ocr_error": self._ocr_error or "нет",
            "wechat_qr_error": self._wechat_qr_error or "нет",
            "detections": len(detections),
        }
        return {"count": len(records), "results": records, "diagnostics": diagnostics}

    def predict_bytes(self, data: bytes, filename: str = "нет", frame_timestamp: str = "нет") -> Dict[str, Any]:
        image = self.decode_image(data)
        return self.predict_array(image=image, filename=filename, frame_timestamp=frame_timestamp)

    def process_video(
        self,
        video_path: Path,
        output_csv: Optional[Path] = None,
        sample_fps: Optional[float] = None,
    ) -> List[Dict[str, str]]:
        self.require_cv2()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"не удалось открыть видео: {video_path}")
        step_fps = sample_fps or self.config.sample_fps
        target_interval_ms = 1000.0 / max(step_fps, 0.001)
        next_sample_ms = 0.0
        merged: Dict[str, Dict[str, str]] = {}
        frame_index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if timestamp_ms + 1e-3 < next_sample_ms:
                    frame_index += 1
                    continue
                next_sample_ms += target_interval_ms
                prediction = self.predict_array(frame, filename=video_path.name, frame_timestamp=str(int(round(timestamp_ms))))
                for record in prediction["results"]:
                    key = dedupe_key(record)
                    if key in merged:
                        merged[key] = merge_records(merged[key], record)
                    else:
                        merged[key] = record
                frame_index += 1
        finally:
            cap.release()
        rows = list(merged.values())
        if output_csv is not None:
            write_csv_rows(output_csv, rows)
        return rows


app = FastAPI(title="Lenta Tech ML Service", version="0.1.0")
service = PriceTagService()


@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "opencv": "yes" if cv2 is not None else "no",
        "ultralytics": "yes" if YOLO is not None else "no",
        "paddleocr": "yes" if PaddleOCR is not None else "no",
        "pyzbar": "yes" if pyzbar_decode is not None else "no",
    }


@app.post("/warmup")
def warmup() -> JSONResponse:
    result = service.warmup()
    status_code = 200 if result["status"] == "ok" else 500
    return JSONResponse(content=result, status_code=status_code)


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    filename: str = Form("нет"),
    frame_timestamp: str = Form("нет"),
) -> JSONResponse:
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="пустой файл")
        resolved_filename = filename if filename != "нет" else file.filename or "нет"
        result = service.predict_bytes(data, filename=resolved_filename, frame_timestamp=frame_timestamp)
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"error": str(exc), "traceback": traceback.format_exc()}) from exc


def write_csv_rows(path: Path, rows: Iterable[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "нет") for column in CSV_COLUMNS})


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    encodings = ["utf-8-sig", "cp1251", "utf-8", "latin-1"]
    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"не удалось прочитать CSV: {path}")


def compare_predictions(predicted_rows: List[Dict[str, str]], reference_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    predicted_by_barcode = {
        sanitize_text(row.get("barcode")): row
        for row in predicted_rows
        if sanitize_text(row.get("barcode")) not in {"", "нет"}
    }
    reference_by_barcode = {
        sanitize_text(row.get("barcode")): row
        for row in reference_rows
        if sanitize_text(row.get("barcode")) not in {"", "нет"}
    }
    predicted_keys = set(predicted_by_barcode)
    reference_keys = set(reference_by_barcode)
    matched = predicted_keys & reference_keys
    field_names = ["product_name", "price_default", "price_card", "discount_amount", "id_sku", "qr_code_barcode"]
    field_accuracy: Dict[str, Dict[str, Any]] = {}
    for field_name in field_names:
        matches = 0
        total = len(matched)
        for barcode in matched:
            predicted_value = normalize_spaces(str(predicted_by_barcode[barcode].get(field_name, ""))).lower()
            reference_value = normalize_spaces(str(reference_by_barcode[barcode].get(field_name, ""))).lower()
            if predicted_value == reference_value:
                matches += 1
        field_accuracy[field_name] = {
            "matches": matches,
            "total": total,
            "accuracy": round(matches / total, 4) if total else 0.0,
        }
    return {
        "predicted_rows": len(predicted_rows),
        "predicted_with_barcode": len(predicted_by_barcode),
        "reference_rows": len(reference_rows),
        "reference_with_barcode": len(reference_by_barcode),
        "matched_barcodes": len(matched),
        "barcode_recall": round(len(matched) / len(reference_by_barcode), 4) if reference_by_barcode else 0.0,
        "barcode_precision": round(len(matched) / len(predicted_by_barcode), 4) if predicted_by_barcode else 0.0,
        "missing_barcodes": sorted(reference_keys - predicted_keys)[:50],
        "extra_barcodes": sorted(predicted_keys - reference_keys)[:50],
        "field_accuracy": field_accuracy,
    }


def image_to_json(service_instance: PriceTagService, image_path: Path, output_path: Optional[Path], filename: Optional[str]) -> Dict[str, Any]:
    data = image_path.read_bytes()
    result = service_instance.predict_bytes(data, filename=filename or image_path.name, frame_timestamp="нет")
    if output_path is not None:
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def video_to_csv(
    service_instance: PriceTagService,
    video_path: Path,
    output_csv: Path,
    sample_fps: float,
    compare_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    rows = service_instance.process_video(video_path=video_path, output_csv=output_csv, sample_fps=sample_fps)
    report: Dict[str, Any] = {
        "output_csv": str(output_csv),
        "rows": len(rows),
        "sample_fps": sample_fps,
    }
    if compare_csv is not None and compare_csv.exists():
        reference_rows = read_csv_rows(compare_csv)
        report["comparison"] = compare_predictions(rows, reference_rows)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8001)

    image_parser = subparsers.add_parser("image")
    image_parser.add_argument("image_path")
    image_parser.add_argument("--output-json")
    image_parser.add_argument("--filename")

    video_parser = subparsers.add_parser("video")
    video_parser.add_argument("video_path")
    video_parser.add_argument("--output-csv", default="predictions.csv")
    video_parser.add_argument("--sample-fps", type=float, default=1.0)
    video_parser.add_argument("--compare-csv")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    local_service = PriceTagService()

    if args.command == "serve":
        if uvicorn is None:
            raise RuntimeError("uvicorn не установлен")
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.command == "image":
        image_path = Path(args.image_path)
        output = Path(args.output_json) if args.output_json else None
        result = image_to_json(local_service, image_path=image_path, output_path=output, filename=args.filename)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "video":
        video_path = Path(args.video_path)
        output_csv = Path(args.output_csv)
        compare_csv = Path(args.compare_csv) if args.compare_csv else None
        report = video_to_csv(
            local_service,
            video_path=video_path,
            output_csv=output_csv,
            sample_fps=args.sample_fps,
            compare_csv=compare_csv,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return


if __name__ == "__main__":
    main()
