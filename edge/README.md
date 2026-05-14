# Edge runtime

Каталог зарезервирован под runtime робота.

## Целевая структура

- `pipeline/`
  GStreamer-конвейер, интеграция с камерами, decode и zero-copy path.
- `infer/`
  RKNN runtime, detector, OCR, barcode/QR modules.
- `buffer/`
  Локальный durable store и retry uploader.
- `config/`
  Профили камер, модели, пороги confidence и key-frame policy.

## Практические правила

- Python не должен быть в hot path продакшн-инференса на роботе.
- Любой кандидат в модель должен проходить измерение на реальном RK3588.
- Любая оптимизация должна проверяться по `fps`, `latency`, `temperature`, `memory`.

