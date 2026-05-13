import time
from pathlib import Path

import cv2

import ml_service


ROOT = Path(__file__).resolve().parent
VIDEO_PATH = ROOT / "25_12-20.mp4"


def load_first_frame():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("failed to read first frame")
    return frame


def main():
    frame = load_first_frame()
    service = ml_service.PriceTagService()
    warmup = service.warmup()
    t0 = time.time()
    result = service.predict_array(frame, filename=VIDEO_PATH.name, frame_timestamp="0")
    elapsed = round(time.time() - t0, 2)
    print("warmup:", warmup)
    print("seconds:", elapsed)
    print("count:", result["count"])
    print("source:", result["diagnostics"]["detector_source"])
    print("ocr_error:", result["diagnostics"]["ocr_error"])


if __name__ == "__main__":
    main()
