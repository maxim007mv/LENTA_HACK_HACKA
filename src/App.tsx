import { useCallback, useEffect, useMemo, useState } from "react";
import { PlayerWithOverlay } from "./components/PlayerWithOverlay";
import { ProcessingOverlay } from "./components/ProcessingOverlay";
import { ResultsTable } from "./components/ResultsTable";
import { VideoUploader } from "./components/VideoUploader";
import { useVideoProcessor } from "./hooks/useVideoProcessor";

const apiUrl = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8080";

const App = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const { records, isProcessing, error, hasData, processVideo, cancelProcessing, clearResults, downloadCsv } =
    useVideoProcessor(apiUrl);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const nextUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(nextUrl);
    return () => {
      URL.revokeObjectURL(nextUrl);
    };
  }, [selectedFile]);

  const metrics = useMemo(() => {
    const uniqueBarcodes = new Set(records.map((record) => record.barcode).filter((value) => value && value !== "нет"));
    const uniqueFrames = new Set(records.map((record) => record.frame_timestamp).filter((value) => value && value !== "нет"));
    return {
      totalRows: records.length,
      uniqueBarcodes: uniqueBarcodes.size,
      uniqueFrames: uniqueFrames.size
    };
  }, [records]);

  const handleFileSelect = useCallback((file: File) => {
    setSelectedFile(file);
  }, []);

  const handleSubmit = useCallback(async () => {
    if (!selectedFile) {
      return;
    }
    await processVideo(selectedFile);
  }, [processVideo, selectedFile]);

  const handleClear = useCallback(() => {
    setSelectedFile(null);
    setPreviewUrl(null);
    clearResults();
  }, [clearResults]);

  const handleDownloadCsv = useCallback(() => {
    const filename = selectedFile ? `${selectedFile.name.replace(/\.[^/.]+$/, "")}_result.csv` : "result.csv";
    downloadCsv(filename);
  }, [downloadCsv, selectedFile]);

  return (
    <div className="min-h-screen bg-[radial-gradient(circle_at_top,#dbeafe_0%,#f8fafc_30%,#e2e8f0_100%)] text-slate-950">
      <div className="mx-auto flex max-w-7xl flex-col gap-6 px-4 py-8 sm:px-6 lg:px-8">
        <header className="rounded-3xl border border-slate-200 bg-white/90 p-6 shadow-panel backdrop-blur">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-xs font-semibold uppercase tracking-[0.26em] text-blue-700">Lenta Tech MVP</p>
              <h1 className="mt-2 text-3xl font-semibold tracking-tight text-slate-950">Автоматическое распознавание ценников</h1>
              <p className="mt-3 max-w-3xl text-sm leading-6 text-slate-600">
                SPA-интерфейс для загрузки видео, запуска обработки через Go-оркестратор и визуализации рамок поверх исходного ролика.
              </p>
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              <MetricCard label="Записей" value={metrics.totalRows.toString()} />
              <MetricCard label="Штрихкодов" value={metrics.uniqueBarcodes.toString()} />
              <MetricCard label="Кадров" value={metrics.uniqueFrames.toString()} />
            </div>
          </div>
        </header>

        <div className="relative">
          <VideoUploader
            selectedFile={selectedFile}
            disabled={isProcessing}
            onFileSelect={handleFileSelect}
            onSubmit={handleSubmit}
            onClear={handleClear}
          />
          <ProcessingOverlay visible={isProcessing} onCancel={cancelProcessing} />
        </div>

        {error ? (
          <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
            {error}
          </div>
        ) : null}

        <div className="grid gap-6 xl:grid-cols-[1.15fr,0.85fr]">
          <PlayerWithOverlay videoUrl={previewUrl} records={records} />

          <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-panel">
            <p className="text-xs font-semibold uppercase tracking-[0.22em] text-blue-700">Pipeline State</p>
            <h3 className="mt-1 text-xl font-semibold text-slate-950">Текущее состояние обработки</h3>
            <div className="mt-5 space-y-4">
              <StatusRow label="Backend API" value={apiUrl} />
              <StatusRow label="Видео" value={selectedFile?.name ?? "не выбрано"} />
              <StatusRow label="Результаты" value={hasData ? "получены" : "отсутствуют"} />
              <StatusRow label="Режим" value={isProcessing ? "обработка" : "ожидание"} />
            </div>
          </section>
        </div>

        <ResultsTable records={records} onDownloadCsv={handleDownloadCsv} />
      </div>
    </div>
  );
};

const MetricCard = ({ label, value }: { label: string; value: string }) => (
  <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3">
    <div className="text-xs uppercase tracking-[0.18em] text-slate-500">{label}</div>
    <div className="mt-1 text-2xl font-semibold text-slate-950">{value}</div>
  </div>
);

const StatusRow = ({ label, value }: { label: string; value: string }) => (
  <div className="flex items-center justify-between gap-4 rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3">
    <span className="text-sm text-slate-500">{label}</span>
    <span className="max-w-[60%] truncate text-sm font-semibold text-slate-900">{value}</span>
  </div>
);

export default App;
