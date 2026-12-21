import { lazy, Suspense, useEffect } from "react";
import { useUi } from "@/stores/ui";
import { TopBar } from "@/components/layout/TopBar";
import { TelemetryPanel } from "@/components/telemetry/TelemetryPanel";
import { QuickSettings } from "@/components/layout/QuickSettings";
import { LogsPanel } from "@/components/layout/LogsPanel";
import { useEngine } from "@/stores/engine";
import { DialogHost } from "@/components/ui/dialog";
import { Diagnostics, markReady } from "@/components/layout/Diagnostics";

// Carga diferida: cada pestaña solo se descarga/parsea al abrirla (requisito 8.5).
const ChatView = lazy(() => import("@/components/chat/ChatView"));
const ModelsPage = lazy(() => import("@/pages/ModelsPage"));
const DownloadPage = lazy(() => import("@/pages/DownloadPage"));
const ServerPage = lazy(() => import("@/pages/ServerPage"));
const SettingsPage = lazy(() => import("@/pages/SettingsPage"));

const PAGES = {
  chat: ChatView,
  models: ModelsPage,
  download: DownloadPage,
  server: ServerPage,
  settings: SettingsPage,
} as const;

export default function App() {
  const { tab, theme, telemetryOpen } = useUi();
  const Page = PAGES[tab];

  useEffect(() => {
    void useEngine.getState().init();
    requestAnimationFrame(() => void markReady());
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  return (
    <div className="flex h-full flex-col">
      <TopBar />
      <div className="flex min-h-0 flex-1">
        {telemetryOpen && <TelemetryPanel />}
        <div className="flex min-w-0 flex-1 flex-col">
          <main className="min-h-0 flex-1">
            <Suspense fallback={<div className="p-6 text-sm text-muted">Cargando…</div>}>
              <Page />
            </Suspense>
          </main>
          <LogsPanel />
        </div>
        <QuickSettings />
      </div>
      <Diagnostics />
      <DialogHost />
    </div>
  );
}
