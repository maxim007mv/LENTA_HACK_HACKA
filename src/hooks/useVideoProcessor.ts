import { useCallback, useMemo, useRef, useState } from "react";
import type { PriceTagRecord, UploadApiResponse } from "../types";

const csvColumns: Array<keyof PriceTagRecord> = [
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
  "action_code_qr"
];

const emptyRecordValue = "нет";

const normalizeRecord = (record: Partial<PriceTagRecord>): PriceTagRecord => ({
  filename: record.filename ?? emptyRecordValue,
  product_name: record.product_name ?? emptyRecordValue,
  price_default: record.price_default ?? emptyRecordValue,
  price_card: record.price_card ?? emptyRecordValue,
  price_discount: record.price_discount ?? emptyRecordValue,
  barcode: record.barcode ?? emptyRecordValue,
  discount_amount: record.discount_amount ?? emptyRecordValue,
  id_sku: record.id_sku ?? emptyRecordValue,
  print_datetime: record.print_datetime ?? emptyRecordValue,
  code: record.code ?? emptyRecordValue,
  additional_info: record.additional_info ?? emptyRecordValue,
  color: record.color ?? emptyRecordValue,
  special_symbols: record.special_symbols ?? emptyRecordValue,
  frame_timestamp: record.frame_timestamp ?? emptyRecordValue,
  x_min: record.x_min ?? emptyRecordValue,
  y_min: record.y_min ?? emptyRecordValue,
  x_max: record.x_max ?? emptyRecordValue,
  y_max: record.y_max ?? emptyRecordValue,
  qr_code_barcode: record.qr_code_barcode ?? emptyRecordValue,
  price1_qr: record.price1_qr ?? emptyRecordValue,
  price2_qr: record.price2_qr ?? emptyRecordValue,
  price3_qr: record.price3_qr ?? emptyRecordValue,
  price4_qr: record.price4_qr ?? emptyRecordValue,
  wholesale_level_1_count: record.wholesale_level_1_count ?? emptyRecordValue,
  wholesale_level_1_price: record.wholesale_level_1_price ?? emptyRecordValue,
  wholesale_level_2_count: record.wholesale_level_2_count ?? emptyRecordValue,
  wholesale_level_2_price: record.wholesale_level_2_price ?? emptyRecordValue,
  action_price_qr: record.action_price_qr ?? emptyRecordValue,
  action_code_qr: record.action_code_qr ?? emptyRecordValue
});

const escapeCsv = (value: string): string => {
  const normalized = value ?? "";
  if (/[",\n]/.test(normalized)) {
    return `"${normalized.replace(/"/g, "\"\"")}"`;
  }
  return normalized;
};

const buildCsvBlob = (records: PriceTagRecord[]): Blob => {
  const header = csvColumns.join(",");
  const rows = records.map((record) =>
    csvColumns.map((column) => escapeCsv(record[column] ?? emptyRecordValue)).join(",")
  );
  return new Blob([[header, ...rows].join("\n")], {
    type: "text/csv;charset=utf-8"
  });
};

export interface UseVideoProcessorState {
  records: PriceTagRecord[];
  isProcessing: boolean;
  error: string | null;
  hasData: boolean;
  processVideo: (file: File) => Promise<void>;
  cancelProcessing: () => void;
  clearResults: () => void;
  downloadCsv: (filename?: string) => void;
}

export const useVideoProcessor = (apiUrl: string): UseVideoProcessorState => {
  const [records, setRecords] = useState<PriceTagRecord[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  const processVideo = useCallback(
    async (file: File) => {
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      setIsProcessing(true);
      setError(null);

      try {
        const formData = new FormData();
        formData.append("video", file);

        const response = await fetch(`${apiUrl}/upload`, {
          method: "POST",
          body: formData,
          signal: controller.signal
        });

        if (!response.ok) {
          const message = await response.text();
          throw new Error(message || `HTTP ${response.status}`);
        }

        const payload = (await response.json()) as UploadApiResponse;
        const normalized = Array.isArray(payload.records)
          ? payload.records.map((record) => normalizeRecord(record))
          : [];

        setRecords(normalized);
      } catch (caught) {
        if (caught instanceof DOMException && caught.name === "AbortError") {
          setError("Обработка была отменена пользователем.")
          return;
        }
        const message = caught instanceof Error ? caught.message : "Неизвестная ошибка при отправке видео."
        setError(message);
      } finally {
        setIsProcessing(false);
        if (controllerRef.current === controller) {
          controllerRef.current = null;
        }
      }
    },
    [apiUrl]
  );

  const cancelProcessing = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    setIsProcessing(false);
  }, []);

  const clearResults = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    setRecords([]);
    setError(null);
    setIsProcessing(false);
  }, []);

  const downloadCsv = useCallback(
    (filename = "result.csv") => {
      if (records.length === 0) {
        return;
      }
      const blob = buildCsvBlob(records);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = filename;
      anchor.style.display = "none";
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      URL.revokeObjectURL(url);
    },
    [records]
  );

  const hasData = useMemo(() => records.length > 0, [records]);

  return {
    records,
    isProcessing,
    error,
    hasData,
    processVideo,
    cancelProcessing,
    clearResults,
    downloadCsv
  };
};
