# CSV-спецификация

Каждая строка CSV соответствует одному логическому ценнику после дедупликации.

## Колонки

| Поле | Описание | Источник |
| --- | --- | --- |
| `filename` | Имя исходного видеофайла | Метаданные потока |
| `product_name` | Наименование товара | OCR |
| `price_default` | Цена без карты лояльности | OCR |
| `price_card` | Цена по карте | OCR |
| `price_discount` | Цена по акции | OCR |
| `barcode` | EAN/UPC/другой штрихкод | OCR или barcode decoder |
| `discount_amount` | Размер скидки | OCR / derive |
| `id_sku` | Артикул | OCR |
| `print_datetime` | Дата и время печати ценника | OCR |
| `code` | Код зоны выкладки | OCR |
| `additional_info` | Прочий текст | OCR |
| `color` | Цвет ценника (`red`, `yellow`, `white`) | HSV-эвристика |
| `special_symbols` | Маркеры (`Ш`, `К` и т.п.) | OCR |
| `frame_timestamp` | Время фиксации ценника, мс | Edge metadata |
| `x_min` | Левая граница bbox | Detector |
| `y_min` | Верхняя граница bbox | Detector |
| `x_max` | Правая граница bbox | Detector |
| `y_max` | Нижняя граница bbox | Detector |
| `qr_code_barcode` | Значение ключа `barcode/b` из QR | QR parser |
| `price1_qr` | Значение `p1` из QR | QR parser |
| `price2_qr` | Значение `p2` из QR | QR parser |
| `price3_qr` | Значение `p3` из QR | QR parser |
| `price4_qr` | Значение `p4` из QR | QR parser |
| `wholesale_level_1_count` | Первый порог опта | QR parser |
| `wholesale_level_1_price` | Первая оптовая цена | QR parser |
| `wholesale_level_2_count` | Второй порог опта | QR parser |
| `wholesale_level_2_price` | Вторая оптовая цена | QR parser |
| `action_price_qr` | Акционная цена из QR | QR parser |
| `action_code_qr` | Акционный код из QR | QR parser |

## Правила заполнения

- Если поле отсутствует на физическом ценнике, выгружается строка `нет`.
- Если поле присутствует, но confidence ниже порога, поле остается пустым.
- Для строковых значений используется UTF-8.
- Разделитель CSV - запятая.
- Экранирование значений - по стандартным правилам RFC 4180.

## Пример строки

```csv
filename,product_name,price_default,price_card,price_discount,barcode,discount_amount,id_sku,print_datetime,code,additional_info,color,special_symbols,frame_timestamp,x_min,y_min,x_max,y_max,qr_code_barcode,price1_qr,price2_qr,price3_qr,price4_qr,wholesale_level_1_count,wholesale_level_1_price,wholesale_level_2_count,wholesale_level_2_price,action_price_qr,action_code_qr
aisle-07-pass-003.mp4,Кофе зерновой,599.99,549.99,499.99,4601234567890,-17%,SKU-102938,2026-05-14T08:11:00Z,A-07,арабика 1 кг,red,К,18420,812,336,1042,514,4601234567890,599.99,549.99,499.99,нет,3,529.99,6,509.99,479.99,PROMO42
```

