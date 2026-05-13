import { useMemo } from "react";
import type { PriceTagRecord } from "../types";

interface ResultsTableProps {
  records: PriceTagRecord[];
  onDownloadCsv: () => void;
}

export const ResultsTable = ({ records, onDownloadCsv }: ResultsTableProps) => {
  const tableRows = useMemo(
    () =>
      records.map((record, index) => ({
        id: `${record.barcode}-${record.id_sku}-${record.frame_timestamp}-${index}`,
        filename: record.filename,
        productName: record.product_name,
        priceDefault: record.price_default,
        priceCard: record.price_card,
        barcode: record.barcode,
        timestamp: record.frame_timestamp,
        discount: record.discount_amount,
        sku: record.id_sku,
        qr: record.qr_code_barcode
      })),
    [records]
  );

  return (
    <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-panel">
      <div className="mb-4 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.22em] text-blue-700">Recognition Table</p>
          <h3 className="mt-1 text-xl font-semibold text-slate-950">Структурированные результаты</h3>
        </div>
        <button
          type="button"
          onClick={onDownloadCsv}
          disabled={records.length === 0}
          className="rounded-xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-400"
        >
          Скачать CSV
        </button>
      </div>

      <div className="overflow-hidden rounded-2xl border border-slate-200">
        <div className="max-h-[520px] overflow-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="sticky top-0 bg-slate-950 text-slate-100">
              <tr>
                <th className="px-4 py-3 font-semibold">Файл</th>
                <th className="px-4 py-3 font-semibold">Товар</th>
                <th className="px-4 py-3 font-semibold">Без карты</th>
                <th className="px-4 py-3 font-semibold">С картой</th>
                <th className="px-4 py-3 font-semibold">Скидка</th>
                <th className="px-4 py-3 font-semibold">Barcode</th>
                <th className="px-4 py-3 font-semibold">ID SKU</th>
                <th className="px-4 py-3 font-semibold">QR</th>
                <th className="px-4 py-3 font-semibold">Timestamp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {tableRows.length === 0 ? (
                <tr>
                  <td className="px-4 py-10 text-center text-sm text-slate-500" colSpan={9}>
                    Данные ещё не получены.
                  </td>
                </tr>
              ) : (
                tableRows.map((row) => (
                  <tr key={row.id} className="align-top transition hover:bg-blue-50/60">
                    <td className="whitespace-nowrap px-4 py-3 text-slate-600">{row.filename}</td>
                    <td className="min-w-[340px] px-4 py-3 font-medium text-slate-900">{row.productName}</td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-700">{row.priceDefault}</td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-700">{row.priceCard}</td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-700">{row.discount}</td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-slate-600">{row.barcode}</td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-slate-600">{row.sku}</td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-slate-600">{row.qr}</td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-600">{row.timestamp}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
};
