export interface PriceTagRecord {
  filename: string;
  product_name: string;
  price_default: string;
  price_card: string;
  price_discount: string;
  barcode: string;
  discount_amount: string;
  id_sku: string;
  print_datetime: string;
  code: string;
  additional_info: string;
  color: string;
  special_symbols: string;
  frame_timestamp: string;
  x_min: string;
  y_min: string;
  x_max: string;
  y_max: string;
  qr_code_barcode: string;
  price1_qr: string;
  price2_qr: string;
  price3_qr: string;
  price4_qr: string;
  wholesale_level_1_count: string;
  wholesale_level_1_price: string;
  wholesale_level_2_count: string;
  wholesale_level_2_price: string;
  action_price_qr: string;
  action_code_qr: string;
}

export interface UploadApiResponse {
  count: number;
  records: PriceTagRecord[];
}

export interface PlayerBox {
  id: string;
  timestampMs: number;
  xMin: number;
  yMin: number;
  xMax: number;
  yMax: number;
  label: string;
  barcode: string;
  productName: string;
  priceCard: string;
  priceDefault: string;
  raw: PriceTagRecord;
}
