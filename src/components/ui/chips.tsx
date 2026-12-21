import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import type { Estimate, Fit } from "@/lib/api";

type Tone = "default" | "accent" | "ok" | "warn" | "orange" | "danger" | "violet";

const TONES: Record<Tone, string> = {
  default: "border-border bg-panel-2 text-muted",
  accent: "border-accent/40 bg-accent/10 text-accent",
  ok: "border-ok/40 bg-ok/10 text-ok",
  warn: "border-warn/40 bg-warn/10 text-warn",
  orange: "border-orange/40 bg-orange/10 text-orange",
  danger: "border-danger/40 bg-danger/10 text-danger",
  violet: "border-violet-400/40 bg-violet-400/10 text-violet-300",
};

export function Chip({ children, tone = "default", title, className }: { children: ReactNode; tone?: Tone; title?: string; className?: string }) {
  return (
    <span title={title} className={cn("inline-flex items-center gap-1 whitespace-nowrap rounded border px-1.5 py-0.5 text-[11px] leading-none", TONES[tone], className)}>
      {children}
    </span>
  );
}

const FIT: Record<Fit, { label: string; tone: Tone; dot: string }> = {
  gpu: { label: "Cabe en GPU", tone: "ok", dot: "🟢" },
  hybrid: { label: "GPU + RAM", tone: "warn", dot: "🟡" },
  cpu: { label: "Solo CPU/RAM", tone: "orange", dot: "🟠" },
  none: { label: "No cabe", tone: "danger", dot: "🔴" },
};

const gb = (b: number) => `${(b / 1024 ** 3).toFixed(1)} GB`;

export function FitBadge({ e }: { e: Estimate | null | undefined }) {
  if (!e) return null;
  const f = FIT[e.fit];
  const tip = [
    e.message,
    `Pesos ${gb(e.weights)} · KV ${gb(e.kvCache)} · búferes ${gb(e.compute)} = ${gb(e.total)}`,
    `VRAM libre ${gb(e.vramFree)} · a GPU ${gb(e.vramNeeded)} · a RAM ${gb(e.ramNeeded)}`,
    e.estTps ? `Velocidad estimada ≈ ${e.estTps} tok/s (aproximada)` : "",
  ]
    .filter(Boolean)
    .join("\n");
  return (
    <Chip tone={f.tone} title={tip}>
      {f.dot} {f.label}
      {e.estTps ? <span className="opacity-70">· ~{e.estTps.toFixed(0)} tok/s</span> : null}
    </Chip>
  );
}

export const fmtParams = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)} B` : `${(n / 1e6).toFixed(0)} M`);
export const fmtCtx = (n: number | null | undefined) => (!n ? "—" : n >= 1024 ? `${Math.round(n / 1024)}K` : String(n));
