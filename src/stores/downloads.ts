import { create } from "zustand";
import { listen } from "@tauri-apps/api/event";
import { api, type DownloadLive, type DownloadRow } from "@/lib/api";
import { useEngine } from "./engine";

interface DownloadsStore {
  rows: DownloadRow[];
  live: Record<string, DownloadLive>;
  init: () => Promise<void>;
  refresh: () => Promise<void>;
}

let started = false;

export const useDownloads = create<DownloadsStore>((set, get) => ({
  rows: [],
  live: {},
  refresh: async () => {
    const r = await api.dlList();
    set({ rows: r.rows, live: r.live });
  },
  init: async () => {
    if (started) return;
    started = true;
    await listen<Record<string, DownloadLive>>("download://progress", (e) => set({ live: e.payload }));
    await listen("download://changed", () => void get().refresh());
    // Al terminar un grupo, el modelo aparece en la pestaña Modelos.
    await listen("download://group-done", () => void useEngine.getState().scan());
    await get().refresh();
  },
}));
