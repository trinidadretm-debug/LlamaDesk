import { create } from "zustand";
import { persist } from "zustand/middleware";

export type Tab = "chat" | "models" | "download" | "server" | "settings";
export type Theme = "dark" | "light";

interface UiState {
  tab: Tab;
  theme: Theme;
  telemetryOpen: boolean;
  quickSettingsOpen: boolean;
  conversationsOpen: boolean;
  logsOpen: boolean;
  setTab: (tab: Tab) => void;
  toggleTheme: () => void;
  toggleTelemetry: () => void;
  toggleQuickSettings: () => void;
  toggleConversations: () => void;
  toggleLogs: () => void;
}

export const useUi = create<UiState>()(
  persist(
    (set) => ({
      tab: "chat",
      theme: "dark",
      telemetryOpen: true,
      quickSettingsOpen: false,
      conversationsOpen: true,
      logsOpen: false,
      setTab: (tab) => set({ tab }),
      toggleTheme: () => set((s) => ({ theme: s.theme === "dark" ? "light" : "dark" })),
      toggleTelemetry: () => set((s) => ({ telemetryOpen: !s.telemetryOpen })),
      toggleQuickSettings: () => set((s) => ({ quickSettingsOpen: !s.quickSettingsOpen })),
      toggleConversations: () => set((s) => ({ conversationsOpen: !s.conversationsOpen })),
      toggleLogs: () => set((s) => ({ logsOpen: !s.logsOpen })),
    }),
    {
      name: "llamadesk-ui",
      partialize: (s) => ({
        theme: s.theme,
        telemetryOpen: s.telemetryOpen,
        conversationsOpen: s.conversationsOpen,
      }),
    },
  ),
);
