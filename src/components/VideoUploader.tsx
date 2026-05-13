import { useCallback, useMemo, useRef, useState } from "react";

interface VideoUploaderProps {
  selectedFile: File | null;
  disabled: boolean;
  onFileSelect: (file: File) => void;
  onSubmit: () => void;
  onClear: () => void;
}

const acceptedMimeTypes = new Set(["video/mp4", "video/avi", "video/x-msvideo"]);
const acceptedExtensions = [".mp4", ".avi"];

const isValidVideoFile = (file: File): boolean => {
  const lowerName = file.name.toLowerCase();
  return acceptedMimeTypes.has(file.type) || acceptedExtensions.some((extension) => lowerName.endsWith(extension));
};

export const VideoUploader = ({
  selectedFile,
  disabled,
  onFileSelect,
  onSubmit,
  onClear
}: VideoUploaderProps) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragActive, setIsDragActive] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const accept = useMemo(() => acceptedExtensions.join(","), []);

  const openPicker = useCallback(() => {
    inputRef.current?.click();
  }, []);

  const handleFile = useCallback(
    (file: File | null) => {
      if (!file) {
        return;
      }
      if (!isValidVideoFile(file)) {
        setLocalError("Поддерживаются только видеофайлы MP4 и AVI.")
        return;
      }
      setLocalError(null);
      onFileSelect(file);
    },
    [onFileSelect]
  );

  const handleInputChange = useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      const nextFile = event.target.files?.[0] ?? null;
      handleFile(nextFile);
      event.target.value = "";
    },
    [handleFile]
  );

  const handleDragEnter = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragActive(true);
  }, []);

  const handleDragLeave = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragActive(false);
  }, []);

  const handleDragOver = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    event.dataTransfer.dropEffect = "copy";
  }, []);

  const handleDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      event.stopPropagation();
      setIsDragActive(false);
      const nextFile = event.dataTransfer.files?.[0] ?? null;
      handleFile(nextFile);
    },
    [handleFile]
  );

  return (
    <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-panel">
      <div className="flex flex-col gap-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.22em] text-blue-700">Video Intake</p>
          <h2 className="mt-2 text-2xl font-semibold text-slate-950">Загрузка видео для распознавания ценников</h2>
          <p className="mt-2 text-sm text-slate-500">
            Перетащи файл в область ниже или выбери его вручную. После отправки интерфейс покажет рамки и таблицу распознавания.
          </p>
        </div>

        <div
          className={[
            "relative rounded-3xl border-2 border-dashed px-6 py-10 transition",
            isDragActive ? "border-blue-500 bg-blue-50" : "border-slate-300 bg-slate-50",
            disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer hover:border-blue-400 hover:bg-blue-50/60"
          ].join(" ")}
          onClick={disabled ? undefined : openPicker}
          onDragEnter={disabled ? undefined : handleDragEnter}
          onDragLeave={disabled ? undefined : handleDragLeave}
          onDragOver={disabled ? undefined : handleDragOver}
          onDrop={disabled ? undefined : handleDrop}
          role="button"
          tabIndex={disabled ? -1 : 0}
        >
          <input ref={inputRef} type="file" accept={accept} className="hidden" onChange={handleInputChange} />
          <div className="mx-auto flex max-w-xl flex-col items-center gap-3 text-center">
            <div className="rounded-full bg-slate-900 px-3 py-1 text-xs font-semibold uppercase tracking-[0.22em] text-white">
              Drag & Drop
            </div>
            <div className="text-lg font-medium text-slate-900">Перетащи сюда MP4 или AVI</div>
            <div className="text-sm text-slate-500">Видео будет отправлено в Go-оркестратор, затем обработано Python ML-сервисом.</div>
          </div>
        </div>

        <div className="flex flex-col gap-3 rounded-2xl border border-slate-200 bg-slate-50 px-4 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0">
            <div className="text-xs font-semibold uppercase tracking-[0.18em] text-slate-500">Выбранный файл</div>
            <div className="mt-1 truncate text-sm font-medium text-slate-900">
              {selectedFile ? `${selectedFile.name} · ${(selectedFile.size / 1024 / 1024).toFixed(2)} MB` : "Файл пока не выбран"}
            </div>
            {localError ? <div className="mt-2 text-sm text-rose-600">{localError}</div> : null}
          </div>

          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              onClick={onClear}
              className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition hover:border-slate-400 hover:text-slate-900"
            >
              Очистить
            </button>
            <button
              type="button"
              onClick={onSubmit}
              disabled={!selectedFile || disabled}
              className="rounded-xl bg-blue-700 px-5 py-2 text-sm font-semibold text-white transition hover:bg-blue-800 disabled:cursor-not-allowed disabled:bg-slate-400"
            >
              Отправить на обработку
            </button>
          </div>
        </div>
      </div>
    </section>
  );
};
