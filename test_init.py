import time
import ml_service

print("Запускаем инициализацию...")
service = ml_service.PriceTagService()

t0 = time.time()
print("Грузим OCR (это может занять время на скачивание весов)...")
ocr = service.load_ocr()

print("loaded:", ocr is not None)
print("error:", service._ocr_error)
print("seconds:", round(time.time() - t0, 2))
