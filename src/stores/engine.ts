import { create } from "zustand";
import { listen } from "@tauri-apps/api/event";
import { api, type AppSettings, type EngineState, type LocalModel, type LoadRequest } from "@/lib/api";

const LOG_CAP = 3000;

interface EngineStore {
  state: EngineState | null;
  models: LocalModel[];
  settings: AppSettings | null;
  logs: string[];
  scanning: boolean;
  init: () => Promise<void>;
  scan: () => Promise<void>;
  load: (req: LoadRequest) => Promise<void>;
  stop: () => Promise<void>;
  saveSettings: (patch: Partial<AppSettings>) => Promise<void>;
  refreshSettings: () => Promise<void>;
}

let started = false;

export const useEngine = create<EngineStore>((set, get) => ({
  state: null,
  models: [],
  settings: null,
  logs: [],
  scanning: false,

  init: async () => {
    if (started) return;
    started = true;
    await listen<EngineState>("engine://state", (e) => set({ state: e.payload }));
    await listen<string[]>("engine://log", (e) => {
      const logs = get().logs.concat(e.payload);
      set({ logs: logs.length > LOG_CAP ? logs.slice(-LOG_CAP) : logs });
    });
    const [state, settings, logs] = await Promise.all([api.engineState(), api.settingsGet(), api.engineLogs()]);
    set({ state, settings, logs });
    await get().scan();
  },

  scan: async () => {
    set({ scanning: true });
    try {
      set({ models: await api.modelsScan() });
    } finally {
      set({ scanning: false });
    }
  },

  load: async (req) => {
    // El estado (cargando/listo/error) llega por eventos; aquí solo se espera el final.
    try {
      await api.engineLoad(req);
    } catch {
      /* el error ya está en state.error */
    }
    set({ settings: await api.settingsGet() });
  },

  stop: async () => {
    await api.engineStop();
    // El servidor también carga modelos: refrescar el último usado.
    set({ settings: await api.settingsGet() });
  },

  refreshSettings: async () => set({ settings: await api.settingsGet() }),

  saveSettings: async (patch) => {
    const cur = get().settings;
    if (!cur) return;
    const next = { ...cur, ...patch };
    set({ settings: next });
    await api.settingsSet(next);
  },
}));
