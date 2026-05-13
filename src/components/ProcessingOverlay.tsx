interface ProcessingOverlayProps {
  visible: boolean;
  onCancel: () => void;
}

export const ProcessingOverlay = ({ visible, onCancel }: ProcessingOverlayProps) => {
  if (!visible) {
    return null;
  }

  return (
    <div className="absolute inset-0 z-20 flex items-center justify-center rounded-3xl bg-slate-950/65 backdrop-blur-sm">
      <div className="flex w-full max-w-sm flex-col items-center gap-4 rounded-3xl bg-white px-6 py-8 text-center shadow-panel">
        <div className="h-12 w-12 animate-spin rounded-full border-4 border-slate-200 border-t-blue-700" />
        <div className="space-y-1">
          <div className="text-lg font-semibold text-slate-950">Идёт обработка видео</div>
          <div className="text-sm text-slate-500">Go режет видео на кадры, Python распознаёт ценники, интерфейс ждёт итоговый JSON.</div>
        </div>
        <button
          type="button"
          onClick={onCancel}
          className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition hover:border-slate-400 hover:text-slate-950"
        >
          Отменить запрос
        </button>
      </div>
    </div>
  );
};
