import { Channel, invoke } from "@tauri-apps/api/core";

export type EngineKind = "ik" | "official";
export type Backend = "cuda" | "cpu";
export type EngineStatus = "stopped" | "loading" | "ready" | "error";

export interface EngineState {
  status: EngineStatus;
  engine: EngineKind | null;
  backend: Backend | null;
  version: string;
  model: string | null;
  alias: string | null;
  port: number | null;
  vision: boolean;
  nCtx: number | null;
  args: string[];
  skipped: string[];
  error: string | null;
  notice: string | null;
  loadStartedMs: number | null;
}

export interface LocalModel {
  path: string;
  name: string;
  dir: string;
  size: number;
  parts: number;
  mmproj: string | null;
  moeHint: boolean;
  ikOnly: boolean;
}

export interface ToolSettings {
  enabled: boolean;
  webSearch: boolean;
  fetchUrl: boolean;
  dateTime: boolean;
  maxRounds: number;
  searchProvider: "duckduckgo" | "tavily" | "brave";
  tavilyKey: string | null;
  braveKey: string | null;
}

/** good: holgado en la GPU · slow: repartido con la RAM · cpu: sin GPU NVIDIA · none: no cabe */
export type ImageFit = "good" | "slow" | "cpu" | "none";

export interface ImageModel {
  id: string;
  name: string;
  desc: string;
  license: string;
  nonCommercial: boolean;
  repo: string;
  dir: string;
  recommended: boolean;
  best: string;
  quants: { name: string; size: number; fit: ImageFit; installed: boolean; active: boolean }[];
}

export interface ImageCatalog {
  gpu: string;
  vram: number;
  engineInstalled: boolean;
  ready: boolean;
  models: ImageModel[];
}

export interface ImageSettings {
  designEnabled: boolean;
  backend: "auto" | "none" | "sdcpp" | "a1111" | "comfyui" | "openai";
  imageDir: string;
  /** Modelo de imagen predeterminado («id:cuantización»); vacío = el mejor instalado. */
  imageModel: string;
  outputDir: string;
  freeVram: boolean;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  negative: string;
  sdExe: string;
  sdModelKind: "checkpoint" | "diffusion";
  sdModel: string;
  sdVae: string;
  sdClipL: string;
  sdClipG: string;
  sdT5xxl: string;
  sdLlm: string;
  sdExtraArgs: string;
  a1111Url: string;
  comfyUrl: string;
  comfyWorkflow: string;
  comfyCheckpoint: string;
  openaiUrl: string;
  openaiModel: string;
}

export interface Sampling {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  repeat_penalty?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  seed?: number;
  max_tokens?: number;
  stop?: string[];
}

export interface AppSettings {
  modelDirs: string[];
  engine: EngineKind;
  backend: Backend | null;
  lastModel: string | null;
  downloadDir: string;
  telemetryIntervalMs: number;
  splitMode: "auto" | "gpu" | "manual" | "cpu";
  autoContext: boolean;
  vramMarginMb: number;
  gpuBwGbs: number | null;
  ramBwGbs: number;
  mmprojPref: "f16" | "bf16" | "q8_0" | "ask";
  maxDownloads: number;
  speedLimitKbps: number;
  perfMode: boolean;
  uiLowPriority: boolean;
  numa: boolean;
  tools: ToolSettings;
  image: ImageSettings;
  sampling: Sampling;
}

export interface Conversation {
  id: string;
  title: string;
  systemPrompt: string | null;
  pinned: boolean;
  model: string | null;
  createdAt: number;
  updatedAt: number;
}

export interface ToolTraceItem {
  id: string;
  name: string;
  arguments: string;
  ok?: boolean;
  preview?: string;
  /** Ruta de la imagen creada por la herramienta (crear_imagen / crear_diseno). */
  image?: string | null;
}

export interface MessageStats {
  completionTokens?: number;
  promptTokens?: number;
  tokensPerSecond?: number;
  promptPerSecond?: number;
  ttftMs?: number;
  totalMs?: number;
  finishReason?: string;
}

export interface MessageMeta {
  stats?: MessageStats;
  images?: string[];
  files?: { name: string; chars: number }[];
  /** Texto de los archivos adjuntos (se inyecta como contexto al enviar). */
  fileTexts?: string[];
  tools?: ToolTraceItem[];
  error?: string;
  model?: string;
}

export interface Message {
  id: string;
  conversationId: string;
  seq: number;
  role: "user" | "assistant" | "system";
  content: string;
  reasoning: string | null;
  meta: MessageMeta | null;
  createdAt: number;
}

export type StreamEvent =
  | { type: "delta"; content: string; reasoning: string }
  | { type: "toolCall"; id: string; name: string; arguments: string }
  | { type: "toolResult"; id: string; name: string; ok: boolean; preview: string; image: string | null }
  | {
      type: "done";
      finishReason: string;
      timings: Record<string, number> | null;
      ttftMs: number | null;
      totalMs: number;
      promptTokens: number | null;
      completionTokens: number | null;
      cancelled: boolean;
    }
  | { type: "error"; message: string };

export interface IkOptions {
  fusedMoe: boolean;
  runTimeRepack: boolean;
  attnMaxBatch: number | null;
  mla: number | null;
  offloadBatchSize: number | null;
}

export interface LoadParams {
  model: string;
  mmproj: string | null;
  ctxSize: number | null;
  gpuLayers: string;
  flashAttn: string;
  cacheTypeK: string | null;
  cacheTypeV: string | null;
  batch: number | null;
  ubatch: number | null;
  threads: number | null;
  threadsBatch: number | null;
  parallel: number | null;
  jinja: boolean;
  mmap: boolean;
  mlock: boolean;
  contextShift: boolean | null;
  cpuMoe: boolean;
  nCpuMoe: number | null;
  priority: number | null;
  cpuRange: string | null;
  numa: boolean;
  ropeScaling: string | null;
  ropeFreqScale: number | null;
  yarnOrigCtx: number | null;
  ik: IkOptions;
}

export interface ModelInfo {
  arch: string;
  name: string | null;
  sizeLabel: string | null;
  quant: string | null;
  quantBits: number | null;
  quantNote: string | null;
  ikOnly: boolean;
  unslothDynamic: boolean;
  paramsTotal: number;
  paramsActive: number;
  contextLength: number | null;
  blockCount: number;
  embeddingLength: number | null;
  expertCount: number;
  expertUsedCount: number;
  slidingWindow: number | null;
  vocabSize: number | null;
  hasChatTemplate: boolean;
  supportsTools: boolean;
  supportsThinking: boolean;
  isProjector: boolean;
  splitCount: number;
  weightsBytes: number;
  fileSize: number;
}

export type Fit = "gpu" | "hybrid" | "cpu" | "none";

export interface Estimate {
  fit: Fit;
  weights: number;
  kvCache: number;
  compute: number;
  total: number;
  vramFree: number;
  vramNeeded: number;
  ramNeeded: number;
  gpuLayers: number;
  blockCount: number;
  nCpuMoe: number | null;
  estTps: number | null;
  message: string;
}

export interface ModelProfile {
  params: LoadParams | null;
  sampling: Sampling | null;
  engine: EngineKind | null;
  backend: Backend | null;
  noVision: boolean;
  splits: Record<string, unknown>;
  bench: Record<string, number>;
}

export interface CpuTopology {
  physical: number;
  logical: number;
  pCores: number;
  eCores: number;
  pCoreCpus: number[];
  numaNodes: number;
  features: string[];
}

export interface RepoSummary {
  id: string;
  downloads: number;
  likes: number;
  lastModified: string | null;
  pipeline: string | null;
  tags: string[];
  gated: boolean;
}

export interface RepoFile {
  path: string;
  size: number;
  sha256: string | null;
}

export interface QuantInfo {
  name: string;
  bits: number;
  note: string;
  ikOnly: boolean;
  unslothDynamic: boolean;
}

export interface MmprojOption {
  repo: string;
  path: string;
  size: number;
  sha256: string | null;
  kind: string;
}

export interface QuantEntry {
  name: string;
  files: RepoFile[];
  size: number;
  quant: QuantInfo | null;
  estimate: Estimate | null;
  mmproj: MmprojOption | null;
  mmprojNote: string | null;
  recommended: boolean;
}

export interface RepoDetail {
  repo: string;
  entries: QuantEntry[];
  mmprojs: MmprojOption[];
  vision: boolean;
  moe: boolean;
  info: ModelInfo | null;
  infoError: string | null;
}

export interface DownloadRow {
  id: string;
  groupId: string;
  repo: string;
  file: string;
  dest: string;
  size: number;
  downloaded: number;
  status: "queued" | "downloading" | "paused" | "verifying" | "done" | "error" | "cancelled";
  error: string | null;
  kind: "model" | "mmproj" | "image";
  createdAt: number;
}

export interface DownloadLive {
  downloaded: number;
  speed: number;
  status: string;
}

export interface NewFile {
  repo: string;
  path: string;
  size: number;
  sha256: string | null;
  kind: "model" | "mmproj" | "image";
}

export interface InstalledEngine {
  kind: EngineKind;
  backend: Backend;
  path: string;
  version: string;
  user: boolean;
}

export interface BenchResult {
  label: string;
  genTps: number;
  seconds: number;
  promptTps: number;
  ok: boolean;
  error: string | null;
}

export interface ServerSettings {
  host: string;
  port: number;
  requireKey: boolean;
  corsOrigins: string[];
  maxConcurrent: number;
  perClient: number;
  serverTools: boolean;
  aliases: Record<string, string>;
  defaultModel: string | null;
  maxModels: number;
  keepAliveMin: number;
  parallel: number;
  startWithWindows: boolean;
  autoStart: boolean;
}

export interface ServerStatus {
  running: boolean;
  url: string | null;
  lanUrl: string | null;
  localIp: string | null;
  active: number;
  needsKey: boolean;
  loaded: string[];
  tunnelUrl: string | null;
  tunnelPublic: boolean;
  tailscale: boolean;
}

export interface RequestLog {
  ts: number;
  client: string;
  keyName: string | null;
  endpoint: string;
  model: string;
  tokensIn: number;
  tokensOut: number;
  tps: number | null;
  latencyMs: number;
  status: number;
}

export interface ApiKey {
  id: string;
  name: string;
  prefix: string;
  ratePerMin: number;
  createdAt: number;
  revoked: boolean;
}

export interface ServedModel {
  id: string;
  path: string;
  size: number;
  loaded: boolean;
  vision: boolean;
  aliasOf: string | null;
}

export interface LoadRequest {
  model: string;
  params?: LoadParams;
  engine?: EngineKind;
  backend?: Backend;
  noVision?: boolean;
}

export const api = {
  engineState: () => invoke<EngineState>("engine_state"),
  engineLogs: () => invoke<string[]>("engine_logs"),
  engineInstalled: () => invoke<[EngineKind, Backend, string][]>("engine_installed"),
  engineLoad: (req: LoadRequest) => invoke<EngineState>("engine_load", { req }),
  engineStop: () => invoke<void>("engine_stop"),
  modelsScan: () => invoke<LocalModel[]>("models_scan"),
  modelInfo: (path: string) => invoke<ModelInfo>("model_info", { path }),
  modelEstimate: (path: string, params?: LoadParams) =>
    invoke<{ estimate: Estimate; params: LoadParams; info: ModelInfo }>("model_estimate", { req: { path, params: params ?? null } }),
  profileGet: (path: string) => invoke<ModelProfile>("profile_get", { path }),
  profileSet: (path: string, profile: ModelProfile) => invoke<void>("profile_set", { path, profile }),
  modelDelete: (path: string) => invoke<void>("model_delete", { path }),
  imageCatalog: () => invoke<ImageCatalog>("image_catalog"),
  imageInstall: (id: string, quant: string) => invoke<void>("image_install", { id, quant }),
  modelsMovePlan: (image: boolean, to: string) => invoke<{ files: number; bytes: number; free: number | null }>("models_move_plan", { image, to }),
  modelsMove: (image: boolean, to: string) => invoke<string[]>("models_move", { image, to }),
  cpuInfo: () => invoke<CpuTopology>("cpu_info"),
  enginesInfo: () => invoke<InstalledEngine[]>("engines_info"),
  engineCheckUpdate: () => invoke<{ latest: string; current: string | null; newer: boolean; published: string | null }>("engine_check_update"),
  engineUpdateOfficial: () => invoke<string>("engine_update_official"),
  engineRebuildIk: (variant: "cuda" | "cpu" | "all") => invoke<void>("engine_rebuild_ik", { variant }),
  benchOptimize: (kind: "moe" | "threads" | "engines") => invoke<BenchResult[]>("bench_optimize", { kind }),
  serverStatus: () => invoke<ServerStatus>("server_status"),
  serverStart: () => invoke<ServerStatus>("server_start"),
  serverStop: () => invoke<void>("server_stop"),
  tunnelStart: (isPublic: boolean) => invoke<ServerStatus>("tunnel_start", { public: isPublic }),
  tunnelStop: () => invoke<ServerStatus>("tunnel_stop"),
  serverSettingsGet: () => invoke<ServerSettings>("server_settings_get"),
  serverSettingsSet: (settings: ServerSettings) => invoke<void>("server_settings_set", { settings }),
  serverLogs: () => invoke<RequestLog[]>("server_logs"),
  /** null = libre; si no, el programa que ocupa el puerto. */
  serverPortUser: (host: string, port: number) => invoke<string | null>("server_port_user", { host, port }),
  apiKeysList: () => invoke<ApiKey[]>("api_keys_list"),
  apiKeyCreate: (name: string, ratePerMin: number) => invoke<string>("api_key_create", { name, ratePerMin }),
  apiKeyRevoke: (id: string) => invoke<void>("api_key_revoke", { id }),
  servedModels: () => invoke<ServedModel[]>("served_models"),
  hfSearch: (query: string, sort: string) => invoke<RepoSummary[]>("hf_search", { query, sort }),
  hfRepo: (repo: string) => invoke<RepoDetail>("hf_repo", { repo }),
  secretSet: (name: string, value: string) => invoke<void>("secret_set", { name, value }),
  secretHas: (name: string) => invoke<boolean>("secret_has", { name }),
  dlEnqueue: (files: NewFile[]) => invoke<string>("dl_enqueue", { files }),
  dlList: () => invoke<{ rows: DownloadRow[]; live: Record<string, DownloadLive> }>("dl_list"),
  dlAction: (action: "pause" | "resume" | "cancel" | "resume_all" | "clear", id?: string) => invoke<void>("dl_action", { id: id ?? null, action }),
  settingsGet: () => invoke<AppSettings>("settings_get"),
  settingsSet: (settings: AppSettings) => invoke<void>("settings_set", { settings }),
  convList: () => invoke<Conversation[]>("conv_list"),
  convCreate: (conv: Conversation) => invoke<void>("conv_create", { conv }),
  convUpdate: (id: string, patch: Partial<Pick<Conversation, "title" | "systemPrompt" | "pinned" | "model">>) =>
    invoke<void>("conv_update", { id, patch }),
  convDelete: (id: string) => invoke<void>("conv_delete", { id }),
  msgList: (conversationId: string) => invoke<Message[]>("msg_list", { conversationId }),
  msgUpsert: (msg: Message) => invoke<void>("msg_upsert", { msg }),
  msgDeleteFrom: (conversationId: string, seq: number) => invoke<void>("msg_delete_from", { conversationId, seq }),
  chatStream: (streamId: string, request: { messages: unknown[]; sampling: Sampling; useTools: boolean }, onEvent: (e: StreamEvent) => void) => {
    const ch = new Channel<StreamEvent>();
    ch.onmessage = onEvent;
    return invoke<void>("chat_stream", { streamId, request, onEvent: ch });
  },
  chatCancel: (streamId: string) => invoke<void>("chat_cancel", { streamId }),
};

/** Estimación rápida de tokens (≈ 4 caracteres por token). */
export const estimateTokens = (text: string) => Math.ceil(text.length / 4);

export const uid = () => crypto.randomUUID();
