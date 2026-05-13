import time
from pathlib import Path

import cv2

import ml_service


ROOT = Path(__file__).resolve().parent
VIDEO_PATH = ROOT / "25_12-20.mp4"
FRAME_PATH = ROOT / "runtime_results" / "frame_000001.jpg"


def main() -> None:
    FRAME_PATH.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("failed to read first frame")

    cv2.imwrite(str(FRAME_PATH), frame)

    service = ml_service.PriceTagService()

    t0 = time.time()
    detector = service.load_detector()
    detector_secs = round(time.time() - t0, 2)

    t1 = time.time()
    boxes, source = service.detect_price_tags(frame)
    detect_secs = round(time.time() - t1, 2)

    print("frame_path:", FRAME_PATH)
    print("detector_loaded:", detector is not None)
    print("detector_error:", service._detector_error)
    print("detector_load_sec:", detector_secs)
    print("source:", source)
    print("boxes:", len(boxes))
    if boxes:
        print("first_box:", boxes[0])
    print("detect_sec:", detect_secs)


if __name__ == "__main__":
    main()
