import csv
import json
import mimetypes
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VIDEO_PATH = ROOT / "25_12-20.mp4"
EXPECTED_CSV_PATH = ROOT / "25_12-20.csv"
OUTPUT_DIR = ROOT / "runtime_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_JSON_PATH = OUTPUT_DIR / "25_12-20.response.json"
RAW_CSV_PATH = OUTPUT_DIR / "25_12-20.generated.csv"
REPORT_PATH = OUTPUT_DIR / "25_12-20.report.txt"
UPLOAD_URL = "http://127.0.0.1:8080/upload"
NO_VALUE = "\u043d\u0435\u0442"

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


def normalize(value):
    if value is None:
        return ""
    return str(value).strip()


def meaningful(value):
    text = normalize(value)
    return text != "" and text.lower() != NO_VALUE


def build_key(row):
    barcode = normalize(row.get("barcode"))
    id_sku = normalize(row.get("id_sku"))
    product_name = normalize(row.get("product_name"))
    frame_timestamp = normalize(row.get("frame_timestamp"))
    if meaningful(barcode):
        return f"barcode:{barcode}"
    if meaningful(id_sku):
        return f"id_sku:{id_sku}"
    if meaningful(product_name) or meaningful(frame_timestamp):
        return f"fallback:{product_name}|{frame_timestamp}"
    return ""


def build_multipart(video_path):
    boundary = f"----LentaBoundary{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(video_path.name)[0] or "application/octet-stream"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="video"; filename="{video_path.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    body = head + video_path.read_bytes() + tail
    return boundary, body


def upload_video(video_path):
    boundary, body = build_multipart(video_path)
    request = urllib.request.Request(
        UPLOAD_URL,
        data=body,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            payload = response.read()
            status = response.status
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        status = exc.code
    duration = round(time.time() - started, 2)
    return status, payload, duration


def save_csv(records):
    with RAW_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in records:
            row = {}
            for column in CSV_COLUMNS:
                value = record.get(column)
                if value is None:
                    row[column] = NO_VALUE
                else:
                    row[column] = str(value)
            writer.writerow(row)


def read_expected_rows():
    with EXPECTED_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def compare_records(actual_rows, expected_rows):
    actual_by_key = {}
    for row in actual_rows:
        key = build_key(row)
        if key:
            actual_by_key[key] = row

    expected_by_key = {}
    for row in expected_rows:
        key = build_key(row)
        if key:
            expected_by_key[key] = row

    actual_keys = set(actual_by_key)
    expected_keys = set(expected_by_key)
    matched_keys = sorted(actual_keys & expected_keys)
    missing_keys = sorted(expected_keys - actual_keys)
    extra_keys = sorted(actual_keys - expected_keys)

    field_checks = [
        "product_name",
        "price_default",
        "price_card",
        "barcode",
        "id_sku",
        "discount_amount",
    ]
    field_matches = 0
    field_total = 0
    per_key_diffs = []
    for key in matched_keys:
        actual = actual_by_key[key]
        expected = expected_by_key[key]
        diff = {}
        for field in field_checks:
            field_total += 1
            if normalize(actual.get(field)) == normalize(expected.get(field)):
                field_matches += 1
            else:
                diff[field] = {
                    "actual": normalize(actual.get(field)),
                    "expected": normalize(expected.get(field)),
                }
        if diff:
            per_key_diffs.append({"key": key, "diff": diff})

    return {
        "actual_total_rows": len(actual_rows),
        "expected_total_rows": len(expected_rows),
        "actual_unique_keys": len(actual_keys),
        "expected_unique_keys": len(expected_keys),
        "matched_keys": len(matched_keys),
        "missing_keys": len(missing_keys),
        "extra_keys": len(extra_keys),
        "field_match_ratio": round(field_matches / field_total, 4) if field_total else 0.0,
        "sample_missing_keys": missing_keys[:10],
        "sample_extra_keys": extra_keys[:10],
        "sample_differences": per_key_diffs[:5],
    }


def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")
    if not EXPECTED_CSV_PATH.exists():
        raise FileNotFoundError(f"Expected CSV not found: {EXPECTED_CSV_PATH}")

    print(f"Uploading: {VIDEO_PATH.name}")
    status, payload, duration = upload_video(VIDEO_PATH)
    print(f"HTTP status: {status}")
    print(f"Duration: {duration} sec")

    RAW_JSON_PATH.write_bytes(payload)
    print(f"Saved raw response: {RAW_JSON_PATH}")

    parsed = json.loads(payload.decode("utf-8"))
    if status != 200:
        report = {
            "status": status,
            "duration_sec": duration,
            "error": parsed,
        }
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report: {REPORT_PATH}")
        return

    records = parsed.get("records", [])
    if not isinstance(records, list):
        raise RuntimeError("Unexpected response format: records is not a list")

    save_csv(records)
    print(f"Saved generated csv: {RAW_CSV_PATH}")

    expected_rows = read_expected_rows()
    comparison = compare_records(records, expected_rows)
    report = {
        "status": status,
        "duration_sec": duration,
        "response_count": parsed.get("count"),
        "comparison": comparison,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
