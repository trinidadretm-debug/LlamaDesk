import { useEffect, useRef } from "react";

/** Mini-gráfica en <canvas>: un solo dibujo por cambio, sin SVG ni librerías. */
export function Sparkline({ data, max, color = "#2f81ff", height = 32 }: { data: number[]; max?: number; color?: string; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth;
    if (c.width !== w * dpr) {
      c.width = w * dpr;
      c.height = height * dpr;
    }
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, height);
    if (data.length < 2) return;
    const top = max ?? Math.max(1, ...data) * 1.15;
    const step = w / 59;
    const x0 = w - (data.length - 1) * step;
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = x0 + i * step;
      const y = height - (Math.min(v, top) / top) * (height - 2) - 1;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.lineTo(w, height);
    ctx.lineTo(x0, height);
    ctx.closePath();
    ctx.globalAlpha = 0.12;
    ctx.fillStyle = color;
    ctx.fill();
    ctx.globalAlpha = 1;
  }, [data, max, color, height]);
  return <canvas ref={ref} style={{ width: "100%", height }} className="block" />;
}
