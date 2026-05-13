import { useEffect, useMemo, useRef, useState } from "react";
import type { PlayerBox, PriceTagRecord } from "../types";

interface PlayerWithOverlayProps {
  videoUrl: string | null;
  records: PriceTagRecord[];
}

const toleranceMs = 650;

const toNumber = (value: string): number => {
  const normalized = value.replace(",", ".");
  const parsed = Number.parseFloat(normalized);
  return Number.isFinite(parsed) ? parsed : 0;
};

const buildBoxId = (record: PriceTagRecord, index: number): string =>
  `${record.barcode}-${record.id_sku}-${record.frame_timestamp}-${index}`;

export const PlayerWithOverlay = ({ videoUrl, records }: PlayerWithOverlayProps) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const [currentTimeMs, setCurrentTimeMs] = useState(0);

  const boxes = useMemo<PlayerBox[]>(
    () =>
      records.map((record, index) => ({
        id: buildBoxId(record, index),
        timestampMs: toNumber(record.frame_timestamp),
        xMin: toNumber(record.x_min),
        yMin: toNumber(record.y_min),
        xMax: toNumber(record.x_max),
        yMax: toNumber(record.y_max),
        barcode: record.barcode,
        productName: record.product_name,
        priceCard: record.price_card,
        priceDefault: record.price_default,
        label: [record.product_name, record.price_card !== "нет" ? `карта ${record.price_card}` : "", record.barcode !== "нет" ? record.barcode : ""]
          .filter(Boolean)
          .join(" · "),
        raw: record
      })),
    [records]
  );

  const boxesByTimestamp = useMemo(() => {
    const map = new Map<number, PlayerBox[]>();
    for (const box of boxes) {
      const list = map.get(box.timestampMs) ?? [];
      list.push(box);
      map.set(box.timestampMs, list);
    }
    return map;
  }, [boxes]);

  const sortedTimestamps = useMemo(
    () => Array.from(boxesByTimestamp.keys()).sort((left, right) => left - right),
    [boxesByTimestamp]
  );

  const activeBoxes = useMemo(() => {
    if (sortedTimestamps.length === 0) {
      return [] as PlayerBox[];
    }
    let nearestTimestamp = sortedTimestamps[0];
    let nearestDistance = Math.abs(sortedTimestamps[0] - currentTimeMs);
    for (let index = 1; index < sortedTimestamps.length; index += 1) {
      const candidate = sortedTimestamps[index];
      const distance = Math.abs(candidate - currentTimeMs);
      if (distance < nearestDistance) {
        nearestTimestamp = candidate;
        nearestDistance = distance;
      }
    }
    if (nearestDistance > toleranceMs) {
      return [] as PlayerBox[];
    }
    return boxesByTimestamp.get(nearestTimestamp) ?? [];
  }, [boxesByTimestamp, currentTimeMs, sortedTimestamps]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) {
      return;
    }

    const tick = () => {
      setCurrentTimeMs(video.currentTime * 1000);
      animationFrameRef.current = window.requestAnimationFrame(tick);
    };

    const start = () => {
      if (animationFrameRef.current === null) {
        animationFrameRef.current = window.requestAnimationFrame(tick);
      }
    };

    const stop = () => {
      if (animationFrameRef.current !== null) {
        window.cancelAnimationFrame(animationFrameRef.current);
        animationFrameRef.current = null;
      }
    };

    const sync = () => {
      setCurrentTimeMs(video.currentTime * 1000);
    };

    video.addEventListener("play", start);
    video.addEventListener("pause", stop);
    video.addEventListener("seeked", sync);
    video.addEventListener("timeupdate", sync);
    video.addEventListener("loadedmetadata", sync);

    if (!video.paused) {
      start();
    }

    return () => {
      stop();
      video.removeEventListener("play", start);
      video.removeEventListener("pause", stop);
      video.removeEventListener("seeked", sync);
      video.removeEventListener("timeupdate", sync);
      video.removeEventListener("loadedmetadata", sync);
    };
  }, [videoUrl]);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) {
      return;
    }

    const rect = video.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) {
      return;
    }

    const devicePixelRatio = window.devicePixelRatio || 1;
    canvas.width = rect.width * devicePixelRatio;
    canvas.height = rect.height * devicePixelRatio;
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;

    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }

    context.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    context.clearRect(0, 0, rect.width, rect.height);

    if (video.videoWidth === 0 || video.videoHeight === 0) {
      return;
    }

    const scaleX = rect.width / video.videoWidth;
    const scaleY = rect.height / video.videoHeight;

    for (const box of activeBoxes) {
      const x = box.xMin * scaleX;
      const y = box.yMin * scaleY;
      const width = Math.max((box.xMax - box.xMin) * scaleX, 1);
      const height = Math.max((box.yMax - box.yMin) * scaleY, 1);

      context.strokeStyle = "#2563eb";
      context.lineWidth = 2;
      context.fillStyle = "rgba(37, 99, 235, 0.12)";
      context.fillRect(x, y, width, height);
      context.strokeRect(x, y, width, height);

      const label = box.label || "Ценник";
      context.font = '600 12px "Segoe UI", sans-serif';
      const textWidth = context.measureText(label).width;
      const tagWidth = Math.min(textWidth + 16, rect.width - x);
      const tagHeight = 24;
      const tagY = Math.max(y - tagHeight - 6, 4);

      context.fillStyle = "#0f172a";
      context.fillRect(x, tagY, tagWidth, tagHeight);
      context.fillStyle = "#ffffff";
      context.fillText(label, x + 8, tagY + 16);
    }
  }, [activeBoxes, currentTimeMs, videoUrl]);

  if (!videoUrl) {
    return (
      <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-panel">
        <div className="flex min-h-[360px] items-center justify-center rounded-3xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
          После загрузки видео здесь появится плеер с синхронным Canvas-оверлеем.
        </div>
      </section>
    );
  }

  return (
    <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-panel">
      <div className="mb-4 flex items-center justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.22em] text-blue-700">Overlay Player</p>
          <h3 className="mt-1 text-xl font-semibold text-slate-950">Видео с ограничительными рамками</h3>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-2 text-right">
          <div className="text-xs uppercase tracking-[0.18em] text-slate-500">Текущий кадр</div>
          <div className="text-sm font-semibold text-slate-900">{Math.round(currentTimeMs)} ms</div>
        </div>
      </div>

      <div className="relative overflow-hidden rounded-3xl border border-slate-200 bg-slate-950">
        <video ref={videoRef} src={videoUrl} controls className="block h-auto w-full" />
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 z-10" />
      </div>

      <div className="mt-4 grid gap-3 md:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3">
          <div className="text-xs uppercase tracking-[0.18em] text-slate-500">Активные рамки</div>
          <div className="mt-1 text-lg font-semibold text-slate-950">{activeBoxes.length}</div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3">
          <div className="text-xs uppercase tracking-[0.18em] text-slate-500">Всего распознано</div>
          <div className="mt-1 text-lg font-semibold text-slate-950">{records.length}</div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3">
          <div className="text-xs uppercase tracking-[0.18em] text-slate-500">Точность привязки</div>
          <div className="mt-1 text-lg font-semibold text-slate-950">± {toleranceMs} ms</div>
        </div>
      </div>
    </section>
  );
};
