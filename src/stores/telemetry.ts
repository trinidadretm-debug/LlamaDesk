import { create } from "zustand";
import { listen } from "@tauri-apps/api/event";
import { invoke } from "@tauri-apps/api/core";

export interface GpuInfo {
  index: number;
  name: string;
  vendor: string;
  util: number | null;
  vramTotal: number;
  vramUsed: number;
  tempC: number | null;
  powerW: number | null;
  clockMhz: number | null;
  approximate: boolean;
}

export interface CpuSample {
  cpuTotal: number;
  cpuCores: number[];
  cpuName: string;
  physicalCores: number;
  logicalCores: number;
  ramTotal: number;
  ramUsed: number;
  appRam: number;
  appCpu: number;
  engineRam: number;
  engineCpu: number;
}

export interface InferenceSample {
  genTps: number | null;
  busy: boolean;
  kvUsage: number | null;
  requestsProcessing: number | null;
  promptTpsAvg: number | null;
  genTpsAvg: number | null;
  /** Tokens de la conversación en curso, también las de agentes externos. */
  ctxUsed: number | null;
  lastGenTps: number | null;
  promptTps: number | null;
  ttftMs: number | null;
}

export interface EngineTele {
  status: string;
  offload: string | null;
  /** Capas en la GPU con sus expertos en RAM (ajuste automático). */
  partialLayers: number | null;
  modelMib: number | null;
  modelGpuMib: number;
  nCtx: number | null;
  cacheType: string | null;
  flashAttn: string | null;
  threads: string | null;
  nCpuMoe: string | null;
  cpuMoe: boolean;
}

const HIST = 60;

interface TelemetryStore {
  gpus: GpuInfo[];
  cpu: CpuSample | null;
  inference: InferenceSample | null;
  engine: EngineTele | null;
  hist: { gpu: number[]; vram: number[]; cpu: number[]; ram: number[]; tps: number[] };
  init: () => Promise<void>;
}

const push = (arr: number[], v: number) => {
  const next = arr.length >= HIST ? arr.slice(1) : arr.slice();
  next.push(v);
  return next;
};

let started = false;

export const useTelemetry = create<TelemetryStore>((set, get) => ({
  gpus: [],
  cpu: null,
  inference: null,
  engine: null,
  hist: { gpu: [], vram: [], cpu: [], ram: [], tps: [] },
  init: async () => {
    if (started) return;
    started = true;
    await listen<Partial<{ gpus: GpuInfo[]; cpu: CpuSample; inference: InferenceSample | null; engine: EngineTele }>>("telemetry://tick", (e) => {
      const d = e.payload;
      const s = get();
      const gpus = d.gpus ?? s.gpus;
      const cpu = d.cpu ?? s.cpu;
      const inference = "inference" in d ? (d.inference ?? null) : s.inference;
      const g = gpus[0];
      set({
        gpus,
        cpu,
        inference,
        engine: d.engine ?? s.engine,
        // Las gráficas avanzan en cada tick aunque el valor no haya cambiado.
        hist: {
          gpu: push(s.hist.gpu, g?.util ?? 0),
          vram: push(s.hist.vram, g ? (g.vramUsed / Math.max(1, g.vramTotal)) * 100 : 0),
          cpu: push(s.hist.cpu, cpu?.cpuTotal ?? 0),
          ram: push(s.hist.ram, cpu ? (cpu.ramUsed / Math.max(1, cpu.ramTotal)) * 100 : 0),
          tps: push(s.hist.tps, inference?.genTps ?? 0),
        },
      });
    });
    // Pedir el estado completo: los envíos anteriores pudieron llegar antes de escuchar.
    await invoke("telemetry_resend");
  },
}));
