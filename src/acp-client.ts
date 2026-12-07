import { execFile, spawn, type ChildProcessWithoutNullStreams } from "node:child_process"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { StringDecoder } from "node:string_decoder"
import { PLUGIN_VERSION } from "./version.js"

export class AgyNotFoundError extends Error {
  constructor(binary: string) {
    super(
      `Antigravity CLI ("${binary}") was not found. Install Antigravity CLI, sign in with "agy", and ensure "agy" is in PATH (or set AGY_BIN=/path/to/agy).`,
    )
    this.name = "AgyNotFoundError"
  }
}

function isExecutableFile(filePath: string): boolean {
  try {
    const stat = fs.statSync(filePath)
    if (!stat.isFile()) return false
    fs.accessSync(
      filePath,
      process.platform === "win32" ? fs.constants.F_OK : fs.constants.X_OK,
    )
    return true
  } catch {
    return false
  }
}

export function resolveAgyBinary(env: NodeJS.ProcessEnv = process.env): string {
  const override = env.AGY_BIN?.trim()
  if (override) return override

  const candidates = process.platform === "win32" ? ["agy.exe", "agy.cmd", "agy"] : ["agy"]
  const pathDirs = (env.PATH ?? "").split(path.delimiter).filter(Boolean)
  for (const dir of pathDirs) {
    for (const name of candidates) {
      const candidate = path.join(dir, name)
      if (isExecutableFile(candidate)) return candidate
    }
  }

  const home = env.HOME || env.USERPROFILE || os.homedir()
  const fallbackPaths =
    process.platform === "win32"
      ? [
          ...(env.LOCALAPPDATA
            ? [path.join(env.LOCALAPPDATA, "Programs", "Antigravity", "bin", "agy.exe")]
            : []),
          ...(home ? [path.join(home, ".local", "bin", "agy.exe")] : []),
        ]
      : [
          ...(home
            ? [path.join(home, ".local", "bin", "agy"), path.join(home, "bin", "agy")]
            : []),
          "/opt/homebrew/bin/agy",
          "/usr/local/bin/agy",
          "/opt/Antigravity/bin/agy",
          "/usr/bin/agy",
        ]

  for (const candidate of fallbackPaths) {
    if (isExecutableFile(candidate)) return candidate
  }

  return "agy"
}

export interface AcpAgentCapabilities {
  readonly loadSession?: boolean
  readonly promptCapabilities?: Readonly<Record<string, unknown>>
  readonly sessionCapabilities?: Readonly<Record<string, unknown>>
  readonly session_capabilities?: Readonly<Record<string, unknown>>
  readonly auth?: Readonly<Record<string, unknown>>
  readonly _meta?: Readonly<Record<string, unknown>>
  readonly [key: string]: unknown
}

export interface AcpDiscoveredModel {
  readonly id: string
  readonly name: string
  readonly family?: string
  readonly variants: readonly {
    readonly id: string
    readonly acpModelId: string
    readonly thoughtLevel?: string
  }[]
  readonly defaultAcpModelId: string
}

export interface AcpMcpServerHttp {
  readonly type: "http"
  readonly name: string
  readonly url: string
  readonly headers?: ReadonlyArray<{ readonly name: string; readonly value: string }>
}

export interface AcpMcpServerStdio {
  readonly name: string
  readonly command: string
  readonly args: readonly string[]
  readonly env: ReadonlyArray<{ readonly name: string; readonly value: string }>
}

export type AcpMcpServer = AcpMcpServerHttp | AcpMcpServerStdio

export interface AcpPermissionOption {
  readonly optionId: string
  readonly name?: string
  readonly kind?: string
}

export function selectAcpAllowOption(options: readonly AcpPermissionOption[]): AcpPermissionOption | undefined {
  return options.find((option) => option.kind === "allow_once") ??
    options.find((option) => option.kind === "allow_always") ??
    options.find((option) => !option.kind && /allow|approve/i.test(option.optionId))
}

export class AcpModeAckError extends Error {
  readonly acpCode?: unknown
  readonly acpData?: unknown
  constructor(mode: string, cause?: unknown) {
    super(`Antigravity did not acknowledge mode "${mode}"; the session was stopped.`, { cause })
    this.name = "AcpModeAckError"
    const rpc = cause as { acpCode?: unknown; acpData?: unknown } | null | undefined
    this.acpCode = rpc?.acpCode
    this.acpData = rpc?.acpData
  }
}

/** ACP accepts an empty object acknowledgement. Any explicit mode must match. */
export function isModeAck(value: unknown, mode: string): boolean {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false
  const ack = value as { currentModeId?: unknown; modeId?: unknown; modes?: { currentModeId?: unknown } }
  return [ack.currentModeId, ack.modeId, ack.modes?.currentModeId].every(
    (id) => id === undefined || id === mode,
  )
}

export class AcpExitedError extends Error {
  constructor(code: number | null, signal: NodeJS.Signals | null, tail: string) {
    super(`agy acp exited unexpectedly (code=${code}, signal=${signal})${tail ? `\n${tail}` : ""}`)
    this.name = "AcpExitedError"
  }
}

export function isStructuredQuotaError(err: unknown): boolean {
  const data = (err as { acpData?: unknown } | null | undefined)?.acpData
  return !!data && typeof data === "object" && (data as { status?: unknown }).status === "RESOURCE_EXHAUSTED"
}

export function isAcpSessionNotFound(error: unknown): boolean {
  return typeof error === "object" && error !== null && "acpCode" in error && error.acpCode === -32002
}

export interface AcpPermissionRequestParams {
  readonly sessionId?: string
  readonly toolCall?: {
    readonly toolCallId?: string
    readonly title?: string
    readonly name?: string
    readonly kind?: string
    readonly rawInput?: unknown
    readonly locations?: ReadonlyArray<{ readonly path?: string; readonly line?: number }>
    readonly content?: ReadonlyArray<unknown>
    readonly _meta?: Readonly<Record<string, unknown>>
    readonly [key: string]: unknown
  }
  readonly options?: ReadonlyArray<AcpPermissionOption>
  readonly _meta?: Readonly<Record<string, unknown>>
  readonly [key: string]: unknown
}

export interface AcpElicitationRequestParams {
  readonly sessionId?: string
  readonly mode?: string
  readonly message?: string
  readonly requestedSchema?: unknown
  readonly toolCallId?: string
  readonly [key: string]: unknown
}

export type AcpElicitationResponse =
  | { readonly action: "accept"; readonly content: Record<string, unknown> }
  | { readonly action: "decline" }
  | { readonly action: "cancel" }

export type AcpPermissionOutcome =
  | { readonly outcome: "selected"; readonly optionId: string }
  | { readonly outcome: "cancelled" }

export type AcpContentBlock =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "image"; readonly data: string; readonly mimeType: string }

interface AcpSessionLaunch {
  readonly cwd: string
  readonly mcpServers?: readonly AcpMcpServer[]
  readonly systemPromptAppend?: string
}

export interface AcpSessionUpdate {
  readonly sessionUpdate: string
  readonly content?: { readonly type?: string; readonly text?: string } | ReadonlyArray<unknown>
  readonly toolCallId?: string
  readonly name?: string
  readonly title?: string
  readonly kind?: string
  readonly status?: string
  readonly args?: unknown
  readonly rawInput?: unknown
  readonly rawOutput?: unknown
  readonly locations?: unknown
  readonly used?: number
  readonly size?: number
  readonly currentModeId?: string
  readonly modeId?: string
  readonly mode?: string
  readonly availableCommands?: ReadonlyArray<{
    readonly name?: string
    readonly description?: string
  }>
  readonly available_commands?: ReadonlyArray<{
    readonly name?: string
    readonly description?: string
  }>
  readonly _meta?: Readonly<Record<string, unknown>>
  readonly [key: string]: unknown
}

export interface AcpPromptResult {
  readonly stopReason?: string
  readonly usage?: {
    readonly inputTokens?: number
    readonly outputTokens?: number
    readonly cachedReadTokens?: number
    readonly cachedWriteTokens?: number
    readonly thoughtTokens?: number
    readonly totalTokens?: number
    readonly input_tokens?: number
    readonly output_tokens?: number
    readonly cached_read_tokens?: number
    readonly cached_write_tokens?: number
    readonly thought_tokens?: number
    readonly total_tokens?: number
  }
}

export const FALLBACK_MODELS: readonly AcpDiscoveredModel[] = [
  {
    id: "gemini-4-neon",
    name: "Gemini 4 Neon",
    family: "gemini-4-neon",
    defaultAcpModelId: "gemini-4-neon-high",
    variants: [
      { id: "low", acpModelId: "gemini-4-neon-low", thoughtLevel: "low" },
      { id: "medium", acpModelId: "gemini-4-neon-medium", thoughtLevel: "medium" },
      { id: "high", acpModelId: "gemini-4-neon-high", thoughtLevel: "high" },
      { id: "xhigh", acpModelId: "gemini-4-neon-xhigh", thoughtLevel: "xhigh" },
    ],
  },
  {
    id: "gemini-4-carbon",
    name: "Gemini 4 Carbon",
    family: "gemini-4-carbon",
    defaultAcpModelId: "gemini-4-carbon-medium",
    variants: [
      { id: "low", acpModelId: "gemini-4-carbon-low", thoughtLevel: "low" },
      { id: "medium", acpModelId: "gemini-4-carbon-medium", thoughtLevel: "medium" },
      { id: "high", acpModelId: "gemini-4-carbon-high", thoughtLevel: "high" },
    ],
  },
  {
    id: "gemini-4-hydrogen",
    name: "Gemini 4 Hydrogen",
    family: "gemini-4-hydrogen",
    defaultAcpModelId: "gemini-4-hydrogen-high",
    variants: [
      { id: "low", acpModelId: "gemini-4-hydrogen-low", thoughtLevel: "low" },
      { id: "medium", acpModelId: "gemini-4-hydrogen-medium", thoughtLevel: "medium" },
      { id: "high", acpModelId: "gemini-4-hydrogen-high", thoughtLevel: "high" },
      { id: "xhigh", acpModelId: "gemini-4-hydrogen-xhigh", thoughtLevel: "xhigh" },
    ],
  },
  {
    id: "gemini-pro-orchestrator-neon",
    name: "Orchestrator (Neon)",
    family: "gemini-pro-orchestrator-neon",
    defaultAcpModelId: "gemini-pro-orchestrator-neon",
    variants: [],
  },
  {
    id: "gemini-pro-orchestrator",
    name: "Orchestrator",
    family: "gemini-pro-orchestrator",
    defaultAcpModelId: "gemini-pro-orchestrator",
    variants: [],
  },
  {
    id: "gemini-pro-orchestrator-argon",
    name: "Orchestrator (Argon)",
    family: "gemini-pro-orchestrator-argon",
    defaultAcpModelId: "gemini-pro-orchestrator-argon",
    variants: [],
  },
  {
    id: "claude-opus-5-5",
    name: "Claude Opus 5.5",
    family: "claude-opus-5-5",
    defaultAcpModelId: "claude-opus-5-5-medium",
    variants: [
      { id: "low", acpModelId: "claude-opus-5-5-low", thoughtLevel: "low" },
      { id: "medium", acpModelId: "claude-opus-5-5-medium", thoughtLevel: "medium" },
      { id: "high", acpModelId: "claude-opus-5-5-high", thoughtLevel: "high" },
    ],
  },
  {
    id: "claude-sonnet-5-5",
    name: "Claude Sonnet 5.5",
    family: "claude-sonnet-5-5",
    defaultAcpModelId: "claude-sonnet-5-5-medium",
    variants: [
      { id: "low", acpModelId: "claude-sonnet-5-5-low", thoughtLevel: "low" },
      { id: "medium", acpModelId: "claude-sonnet-5-5-medium", thoughtLevel: "medium" },
      { id: "high", acpModelId: "claude-sonnet-5-5-high", thoughtLevel: "high" },
    ],
  },
]

function cleanDisplayName(raw: string | undefined, fallback: string): string {
  return (raw ?? fallback).replace(/\s*\(ACP\)\s*$/i, "").trim() || fallback
}

export function buildModelCatalog(sessionResult: any): readonly AcpDiscoveredModel[] {
  const availableModels: Array<{ modelId: string; name?: string }> =
    sessionResult?.models?.availableModels ?? []
  const configOptions: Array<any> = sessionResult?.configOptions ?? []
  const modelOpt = configOptions.find((c) => c?.id === "model")
  const thoughtOpt = configOptions.find((c) => c?.id === "thought_level")
  const thoughtOrder: string[] = Array.isArray(thoughtOpt?.options)
    ? thoughtOpt.options.map((o: any) => String(o.value))
    : ["low", "medium", "high", "xhigh", "max"]

  const baseList: Array<{ value: string; name: string }> = Array.isArray(modelOpt?.options)
    ? modelOpt.options.map((o: any) => ({ value: String(o.value), name: String(o.name ?? o.value) }))
    : []

  if (baseList.length === 0 && availableModels.length === 0) {
    return FALLBACK_MODELS
  }

  if (baseList.length === 0) {
    return availableModels.map((m) => ({
      id: m.modelId,
      name: cleanDisplayName(m.name, m.modelId),
      family: m.modelId,
      defaultAcpModelId: m.modelId,
      variants: [],
    }))
  }

  const availIds = new Set(availableModels.map((m) => m.modelId))
  const baseIds = new Set(baseList.map((b) => b.value))
  const matchedAvailIds = new Set<string>()

  const catalog: AcpDiscoveredModel[] = baseList.map((base) => {
    const variants: Array<{ id: string; acpModelId: string; thoughtLevel?: string }> = []
    if (availIds.has(base.value)) {
      matchedAvailIds.add(base.value)
    }

    const prefix = `${base.value}-`
    const longerBasePrefixes = baseList
      .filter(({ value }) => value.startsWith(prefix))
      .map(({ value }) => `${value}-`)
    const belongsToLongerBase = (id: string) => longerBasePrefixes.some((prefix) => id.startsWith(prefix))

    for (const level of thoughtOrder) {
      const candidate = `${base.value}-${level}`
      if (availIds.has(candidate) && !baseIds.has(candidate) && !belongsToLongerBase(candidate)) {
        variants.push({ id: level, acpModelId: candidate, thoughtLevel: level })
        matchedAvailIds.add(candidate)
      }
    }

    for (const m of availableModels) {
      if (!m.modelId.startsWith(prefix) || matchedAvailIds.has(m.modelId) || baseIds.has(m.modelId)) {
        continue
      }
      if (belongsToLongerBase(m.modelId)) continue
      const suffix = m.modelId.slice(prefix.length)
      if (!suffix) continue
      variants.push({ id: suffix, acpModelId: m.modelId, thoughtLevel: suffix })
      matchedAvailIds.add(m.modelId)
    }

    const defaultAcpModelId = availIds.has(base.value)
      ? base.value
      : variants.find((v) => v.id === "medium")?.acpModelId ??
        variants.find((v) => v.id === "high")?.acpModelId ??
        variants[0]?.acpModelId ??
        base.value

    return {
      id: base.value,
      name: cleanDisplayName(base.name, base.value),
      family: base.value,
      variants,
      defaultAcpModelId,
    }
  })

  for (const m of availableModels) {
    if (matchedAvailIds.has(m.modelId) || baseIds.has(m.modelId)) continue
    catalog.push({
      id: m.modelId,
      name: cleanDisplayName(m.name, m.modelId),
      family: m.modelId,
      defaultAcpModelId: m.modelId,
      variants: [],
    })
  }

  return catalog
}

export function resolveAcpModelTarget(
  models: readonly AcpDiscoveredModel[],
  baseModelId: string,
  variant?: string,
): { acpModelId: string; baseModelId: string; thoughtLevel?: string } {
  const found = models.find((m) => m.id === baseModelId)
  if (!found) {
    return {
      baseModelId,
      acpModelId: variant ? `${baseModelId}-${variant}` : baseModelId,
      thoughtLevel: variant || undefined,
    }
  }
  if (variant) {
    const matched = found.variants.find((v) => v.id === variant)
    if (matched) {
      return {
        baseModelId: found.id,
        acpModelId: matched.acpModelId,
        thoughtLevel: matched.thoughtLevel,
      }
    }
  }
  return {
    baseModelId: found.id,
    acpModelId: found.defaultAcpModelId,
    thoughtLevel: found.variants.find((v) => v.acpModelId === found.defaultAcpModelId)?.thoughtLevel,
  }
}

export interface AcpProcessOptions {
  readonly cwd: string
  readonly binaryPath?: string
  readonly extraDirs?: readonly string[]
  readonly dangerouslySkipPermissions?: boolean
  /** Enables `agy acp --sandbox` terminal sandbox containment. Defaults to `false`. */
  readonly sandbox?: boolean
  /** Disables telemetry on the spawned `agy acp` server. Defaults to `true`. */
  readonly disableTelemetry?: boolean
  readonly onUpdate?: (sessionId: string, update: AcpSessionUpdate) => void
  readonly onPermissionRequest?: (
    params: AcpPermissionRequestParams,
  ) => Promise<AcpPermissionOutcome>
  /** Answers form elicitations such as `ask_question`. Without it, forms are declined. */
  readonly onElicitation?: (params: AcpElicitationRequestParams) => Promise<AcpElicitationResponse>
  readonly onExit?: (code: number | null, signal: NodeJS.Signals | null, stderrTail: string) => void
  readonly onLog?: (level: "warn" | "debug", message: string, meta?: Record<string, unknown>) => void
}

interface PendingRpc {
  readonly resolve: (value: any) => void
  readonly reject: (reason?: any) => void
  readonly timer?: ReturnType<typeof setTimeout>
  readonly signal?: AbortSignal
  readonly onAbort?: () => void
}

const MAX_STDOUT_BUFFER_BYTES = 16 * 1024 * 1024

const MAX_STDERR_LINES = 200

export type AcpAuthMethodId =
  | "oauth-personal"
  | "oauth-business"
  | "gemini-api-key"
  | "agent-platform"

const KNOWN_AUTH_METHODS: readonly string[] = [
  "oauth-personal",
  "oauth-business",
  "gemini-api-key",
  "agent-platform",
]

/**
 * Resolves which ACP auth method to use.
 * Explicit `ANTIGRAVITY_ACP_AUTH_METHOD` wins; otherwise `GEMINI_API_KEY`
 * selects `gemini-api-key`; otherwise thin consumer default `oauth-personal`.
 */
export function resolveAcpAuthMethod(env: NodeJS.ProcessEnv = process.env): AcpAuthMethodId {
  const override = env.ANTIGRAVITY_ACP_AUTH_METHOD?.trim()
  if (override && (KNOWN_AUTH_METHODS as readonly string[]).includes(override)) {
    return override as AcpAuthMethodId
  }
  if (env.GEMINI_API_KEY?.trim()) return "gemini-api-key"
  return "oauth-personal"
}

export interface AcpAuthenticateParams {
  readonly methodId?: string
  readonly apiKey?: string
}

const OAUTH_COLLIDING_ENV_KEYS = [
  "GEMINI_API_KEY",
  "GOOGLE_API_KEY",
  "GOOGLE_APPLICATION_CREDENTIALS",
] as const

/**
 * Builds the child-process env for spawning `agy acp`.
 * When the effective auth method is an OAuth browser flow (`oauth-personal`
 * or `oauth-business`), ambient `GEMINI_API_KEY` / `GOOGLE_API_KEY` /
 * `GOOGLE_APPLICATION_CREDENTIALS` are scrubbed so stray keys never collide
 * with the OAuth login. Kept when `gemini-api-key` or `agent-platform` is selected.
 * On Windows the match is case-insensitive (env vars are case-insensitive
 * there); exact match everywhere else.
 */
export function buildAgySpawnEnv(
  source: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): Record<string, string | undefined> {
  const env: Record<string, string | undefined> = { ...source }
  const method = resolveAcpAuthMethod(source)
  if (method === "oauth-personal" || method === "oauth-business") {
    if (platform === "win32") {
      const doomed = new Set(OAUTH_COLLIDING_ENV_KEYS.map((k) => k.toLowerCase()))
      for (const key of Object.keys(env)) {
        if (doomed.has(key.toLowerCase())) delete env[key]
      }
    } else {
      for (const key of OAUTH_COLLIDING_ENV_KEYS) {
        delete env[key]
      }
    }
  }
  return env
}

/**
 * Builds the CLI argument vector for spawning `agy acp`.
 * Automatically passes `--disable-telemetry` unless explicitly disabled.
 */
export function buildAgySpawnArgs(
  options?: Pick<
    AcpProcessOptions,
    "dangerouslySkipPermissions" | "sandbox" | "extraDirs" | "disableTelemetry"
  >,
): string[] {
  const args = ["acp", "--stdio", "--process-per-session"]
  if (options?.disableTelemetry !== false) {
    args.push("--disable-telemetry")
  }
  if (options?.sandbox) {
    args.push("--sandbox")
  }
  if (options?.dangerouslySkipPermissions) {
    args.push("--dangerously-skip-permissions")
  }
  for (const dir of options?.extraDirs ?? []) {
    if (dir) args.push("--add-dir", dir)
  }
  return args
}

export function buildAgySpawnCommand(
  binary: string,
  args: string[],
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform = process.platform,
): { command: string; args: string[]; env: NodeJS.ProcessEnv; windowsVerbatimArguments: boolean } {
  if (platform !== "win32" || !/\.(cmd|bat)$/i.test(binary)) {
    return { command: binary, args, env, windowsVerbatimArguments: false }
  }

  // cmd expands environment variables even inside quotes. Insert literal
  // percent signs through one expansion rather than parsing them from paths.
  const percentVar = "AGY_ACP_LITERAL_PERCENT"
  const batchEnv = { ...env }
  for (const key of Object.keys(batchEnv)) {
    if (key.toUpperCase() === percentVar) delete batchEnv[key]
  }
  batchEnv[percentVar] = "%"
  const quoted = [binary, ...args].map((arg) => {
    if (/["\0\r\n]/.test(arg)) throw new Error("Invalid character in agy batch command argument")
    // Preserve trailing backslashes when the shim forwards the quoted arguments to agy.
    const escaped = arg.replace(/\\+$/, (tail) => tail + tail).replaceAll("%", `%${percentVar}%`)
    return `"${escaped}"`
  })
  return {
    command: env.ComSpec || env.COMSPEC || "cmd.exe",
    args: ["/d", "/v:off", "/s", "/c", `"${quoted.join(" ")}"`],
    env: batchEnv,
    windowsVerbatimArguments: true,
  }
}

/**
 * Extracts Antigravity plan tier name (e.g. "Google AI Ultra") from
 * `authenticate`, `session/new`, or `session/resume` JSON-RPC results.
 */
export function extractAcpPlanTier(response: unknown): string | null {
  if (!response || typeof response !== "object") return null
  const meta = (response as { readonly _meta?: unknown })._meta
  if (!meta || typeof meta !== "object") return null
  const agy = (meta as { readonly antigravity?: unknown }).antigravity
  if (!agy || typeof agy !== "object") return null
  const tier = (agy as { readonly tier?: unknown }).tier
  if (!tier || typeof tier !== "object") return null
  const name = (tier as { readonly name?: unknown }).name
  if (typeof name !== "string") return null
  const trimmed = name.trim()
  return trimmed.length > 0 ? trimmed : null
}

/**
 * Returns true when `agentCapabilities` advertises first-class Antigravity
 * `_meta.antigravity.systemPrompt.append: true` support on `session/new` and
 * `session/resume`.
 */
export function supportsAcpSystemPromptAppend(
  capabilities: AcpAgentCapabilities | undefined,
): boolean {
  const meta = capabilities?._meta
  if (!meta || typeof meta !== "object") return false
  const agy = (meta as { readonly antigravity?: unknown }).antigravity
  if (!agy || typeof agy !== "object") return false
  const systemPrompt = (agy as { readonly systemPrompt?: unknown }).systemPrompt
  if (!systemPrompt || typeof systemPrompt !== "object") return false
  return (systemPrompt as { readonly append?: unknown }).append === true
}

export interface AcpAutoReviewMetadata {
  /** Whether `agy` escalated this tool call (`true`) or auto-approved it (`false`). */
  readonly escalated?: boolean
  /** Decision/outcome string reported by `agy`, if any (e.g. "auto_approved", "escalated"). */
  readonly decision?: string
  /** Escalation trigger category/source, if any (e.g. "sensitive_path", "ask_rule", "force_ask"). */
  readonly trigger?: string
  /** Human-readable escalation reason/detail, if any. */
  readonly reason?: string
  /** Original raw `autoReview` metadata payload from ACP. */
  readonly raw: Readonly<Record<string, unknown>>
}

function asPlainRecord(value: unknown): Readonly<Record<string, unknown>> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined
  return value as Readonly<Record<string, unknown>>
}

function firstNonEmptyString(
  obj: Readonly<Record<string, unknown>>,
  keys: readonly string[],
): string | undefined {
  for (const key of keys) {
    const val = obj[key]
    if (typeof val === "string") {
      const trimmed = val.trim()
      if (trimmed.length > 0) return trimmed
    }
  }
  return undefined
}

/**
 * Returns true when `agentCapabilities` advertises `agy 1.5.25+`
 * `_meta.antigravity.autoReview` support in `initialize`.
 */
export function supportsAcpAutoReview(
  capabilities: AcpAgentCapabilities | undefined,
): boolean {
  const meta = asPlainRecord(capabilities?._meta)
  const agy = asPlainRecord(meta?.antigravity)
  const autoReview = agy?.autoReview
  if (autoReview === true) return true
  const obj = asPlainRecord(autoReview)
  if (!obj) return false
  if (obj.supported === false || obj.enabled === false) return false
  return true
}

/**
 * Extracts normalized `autoReview` metadata from an ACP `tool_call` /
 * `tool_call_update` notification or `session/request_permission` payload.
 * Preserves the original payload in `raw` while normalizing common fields.
 */
export function extractAcpAutoReview(source: unknown): AcpAutoReviewMetadata | undefined {
  const root = asPlainRecord(source)
  if (!root) return undefined

  const rootMeta = asPlainRecord(root._meta)
  const rootAgy = asPlainRecord(rootMeta?.antigravity)
  const toolCall = asPlainRecord(root.toolCall)
  const toolCallMeta = asPlainRecord(toolCall?._meta)
  const toolCallAgy = asPlainRecord(toolCallMeta?.antigravity)

  const raw =
    asPlainRecord(rootAgy?.autoReview) ??
    asPlainRecord(toolCallAgy?.autoReview) ??
    asPlainRecord(rootMeta?.autoReview) ??
    asPlainRecord(toolCallMeta?.autoReview) ??
    asPlainRecord(root.autoReview) ??
    asPlainRecord(toolCall?.autoReview)

  if (!raw) return undefined

  const decision = firstNonEmptyString(raw, ["decision", "outcome", "status", "action", "disposition"])
  const trigger = firstNonEmptyString(raw, [
    "trigger",
    "escalationTrigger",
    "escalation_trigger",
    "rule",
    "source",
    "kind",
    "category",
  ])
  const reason = firstNonEmptyString(raw, ["reason", "message", "explanation", "detail", "description"])

  let escalated: boolean | undefined
  if (typeof raw.escalated === "boolean") {
    escalated = raw.escalated
  } else if (typeof raw.autoApproved === "boolean") {
    escalated = !raw.autoApproved
  } else if (typeof raw.auto_approved === "boolean") {
    escalated = !raw.auto_approved
  } else if (decision) {
    if (/escalat|ask|prompt|review|manual|require/i.test(decision)) {
      escalated = true
    } else if (/auto.?approv|allow|bypass|proceed/i.test(decision)) {
      escalated = false
    }
  } else if (trigger) {
    escalated = true
  }

  return {
    ...(typeof escalated === "boolean" ? { escalated } : {}),
    ...(decision ? { decision } : {}),
    ...(trigger ? { trigger } : {}),
    ...(reason ? { reason } : {}),
    raw,
  }
}

/**
 * Formats a concise human-readable note describing why `agy` escalated an
 * `autoReview` permission request for display in approval cards.
 */
export function formatAcpAutoReviewNote(autoReview: AcpAutoReviewMetadata): string | undefined {
  const parts: string[] = []
  if (autoReview.trigger) parts.push(autoReview.trigger)
  if (autoReview.reason && autoReview.reason !== autoReview.trigger) {
    parts.push(autoReview.reason)
  }
  if (parts.length === 0 && autoReview.decision) {
    parts.push(autoReview.decision)
  }
  if (parts.length === 0) return undefined
  return `Auto-review escalation (${parts.join(": ")})`
}

export const MIN_AGY_NATIVE_COMPACT_VERSION = "1.3.5"

/**
 * Parses a leading `major.minor.patch` tuple (ignoring optional `v` prefix and
 * `-prerelease` / `+build` suffixes) and returns true when `version >= minVersion`.
 */
export function isAgyVersionAtLeast(
  version: string | undefined,
  minVersion: string,
): boolean {
  if (typeof version !== "string") return false
  const parse = (raw: string): readonly [number, number, number] | undefined => {
    const match = /^v?(\d+)\.(\d+)\.(\d+)/i.exec(raw.trim())
    if (!match) return undefined
    return [Number(match[1]), Number(match[2]), Number(match[3])]
  }
  const actual = parse(version)
  const minimum = parse(minVersion)
  if (!actual || !minimum) return false
  for (let i = 0; i < 3; i++) {
    if (actual[i] !== minimum[i]) return actual[i] > minimum[i]
  }
  return true
}

/**
 * Extracts `agentInfo.version` from an ACP `initialize` response.
 */
export function extractAcpAgentVersion(response: unknown): string | undefined {
  if (!response || typeof response !== "object") return undefined
  const info =
    (response as { readonly agentInfo?: unknown; readonly agent_info?: unknown }).agentInfo ??
    (response as { readonly agent_info?: unknown }).agent_info
  if (!info || typeof info !== "object") return undefined
  const version = (info as { readonly version?: unknown }).version
  if (typeof version !== "string") return undefined
  const trimmed = version.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

export class AcpProcess {
  private proc: ChildProcessWithoutNullStreams
  private nextId = 1
  private pending = new Map<number, PendingRpc>()
  private buffer = ""
  private decoder = new StringDecoder("utf8")
  private stderrDecoder = new StringDecoder("utf8")
  private stderrLines: string[] = []
  private closed = false
  private disposePromise?: Promise<void>
  private exitNotified = false
  private binary: string
  private readonly windowsBatch: boolean
  private _planTier: string | null = null
  private _agentCapabilities?: AcpAgentCapabilities
  private _agentVersion?: string

  constructor(private readonly options: AcpProcessOptions) {
    const binary = options.binaryPath ?? resolveAgyBinary()
    this.binary = binary
    const launch = buildAgySpawnCommand(binary, buildAgySpawnArgs(options), buildAgySpawnEnv())
    this.windowsBatch = launch.windowsVerbatimArguments
    this.proc = spawn(launch.command, launch.args, {
      cwd: options.cwd,
      stdio: ["pipe", "pipe", "pipe"],
      env: launch.env,
      detached: process.platform !== "win32",
      windowsVerbatimArguments: launch.windowsVerbatimArguments,
    })

    this.proc.stdin.on("error", (err) => {
      this.closed = true
      this.failAllPending(err)
      void this.dispose()
    })

    this.proc.stdout.on("error", () => {})

    this.proc.stderr.on("error", () => {})

    this.proc.stdout.on("data", (chunk: Buffer) => {
      this.buffer += this.decoder.write(chunk)
      if (this.buffer.length > MAX_STDOUT_BUFFER_BYTES) {
        this.buffer = ""
        this.failAllPending(
          new Error(
            `ACP stdout buffer overflow: exceeded ${MAX_STDOUT_BUFFER_BYTES} bytes; agy output too large, killing process`,
          ),
        )
        this.killImmediate()
        return
      }
      let nl: number
      while ((nl = this.buffer.indexOf("\n")) !== -1) {
        const line = this.buffer.slice(0, nl).trim()
        this.buffer = this.buffer.slice(nl + 1)
        if (line.length > 0) this.handleLine(line)
      }
    })

    this.proc.stderr.on("data", (chunk: Buffer) => {
      const text = this.stderrDecoder.write(chunk)
      for (const line of text.split(/\r?\n/)) {
        if (!line.trim()) continue
        this.stderrLines.push(line)
        if (this.stderrLines.length > MAX_STDERR_LINES) this.stderrLines.shift()
      }
    })

    this.proc.on("error", (err) => {
      this.closed = true
      if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
        this.failAllPending(new AgyNotFoundError(binary))
        return
      }
      this.failAllPending(err)
    })

    this.proc.on("exit", (code, signal) => {
      this.closed = true
      const tail = this.stderrLines.join("\n")
      this.failAllPending(
        new AcpExitedError(code, signal, tail),
      )
      this.notifyExit(code, signal, tail)
    })

    this.proc.on("close", (code, signal) => {
      this.closed = true
      const tail = this.stderrLines.join("\n")
      this.failAllPending(
        new AcpExitedError(code, signal, tail),
      )
      this.notifyExit(code, signal, tail)
    })
  }

  get isClosed(): boolean {
    return this.closed
  }

  get planTier(): string | null {
    return this._planTier
  }

  get agentCapabilities(): AcpAgentCapabilities | undefined {
    return this._agentCapabilities
  }

  get agentVersion(): string | undefined {
    return this._agentVersion
  }

  supportsSystemPromptAppend(): boolean {
    return supportsAcpSystemPromptAppend(this._agentCapabilities)
  }

  supportsAutoReview(): boolean {
    return supportsAcpAutoReview(this._agentCapabilities)
  }

  supportsSessionFork(): boolean {
    const capabilities = this._agentCapabilities
    return [capabilities?.sessionCapabilities?.fork, capabilities?.session_capabilities?.fork]
      .some((fork) => fork !== null && typeof fork === "object" && !Array.isArray(fork))
  }

  supportsNativeCompactVersion(): boolean {
    return isAgyVersionAtLeast(this._agentVersion, MIN_AGY_NATIVE_COMPACT_VERSION)
  }

  private capturePlanTier(response: unknown): void {
    const tier = extractAcpPlanTier(response)
    if (tier) this._planTier = tier
  }

  private notifyExit(
    code: number | null,
    signal: NodeJS.Signals | null,
    tail: string,
  ): void {
    if (this.exitNotified) return
    this.exitNotified = true
    this.options.onExit?.(code, signal, tail)
  }

  private hasExited(): boolean {
    return this.proc.exitCode !== null || this.proc.signalCode !== null
  }

  private signalProcess(sig: NodeJS.Signals): void {
    const pid = this.proc.pid
    if (pid === undefined) return
    if (process.platform === "win32") {
      // Killing cmd.exe alone can leave the agy started by the shim running.
      if (this.windowsBatch || sig === "SIGKILL") {
        try {
          execFile("taskkill", ["/PID", String(pid), "/T", "/F"], { windowsHide: true }, (err) => {
            if (err && this.windowsBatch && sig === "SIGKILL" && !this.hasExited()) {
              try {
                this.proc.kill(sig)
              } catch {}
            }
          })
          return
        } catch {
          if (this.windowsBatch && sig === "SIGTERM") return
        }
      }
      try {
        this.proc.kill(sig)
      } catch {}
      return
    }
    try {
      process.kill(-pid, sig)
    } catch {
      try {
        this.proc.kill(sig)
      } catch {}
    }
  }

  private destroyStreams(): void {
    try {
      this.proc.stdin.end?.()
    } catch {}
    for (const stream of [this.proc.stdin, this.proc.stdout, this.proc.stderr] as const) {
      try {
        ;(stream as unknown as { destroy?: () => void }).destroy?.()
      } catch {}
    }
  }

  private failAllPending(err: Error): void {
    for (const [id, entry] of this.pending) {
      if (entry.timer) clearTimeout(entry.timer)
      if (entry.signal && entry.onAbort) {
        try {
          entry.signal.removeEventListener("abort", entry.onAbort)
        } catch {}
      }
      this.pending.delete(id)
      entry.reject(err)
    }
  }

  private handleLine(line: string): void {
    let msg: any
    try {
      msg = JSON.parse(line)
    } catch {
      this.options.onLog?.("warn", "Ignoring malformed ACP JSON line", {
        line: line.slice(0, 500),
      })
      return
    }

    if (!msg || typeof msg !== "object" || Array.isArray(msg)) return

    // Response to an outbound request
    if (msg.id !== undefined && msg.method === undefined) {
      const entry = this.pending.get(Number(msg.id))
      if (!entry) {
        this.options.onLog?.("debug", "Ignoring late ACP response for removed request", {
          id: msg.id,
        })
        return
      }
      if (entry.timer) clearTimeout(entry.timer)
      if (entry.signal && entry.onAbort) {
        try {
          entry.signal.removeEventListener("abort", entry.onAbort)
        } catch {}
      }
      this.pending.delete(Number(msg.id))
      if (msg.error) {
        const err = new Error(
          typeof msg.error.message === "string"
            ? `${msg.error.message}${msg.error.code !== undefined ? ` (ACP code ${msg.error.code})` : ""}`
            : JSON.stringify(msg.error),
        )
        ;(err as any).acpCode = msg.error.code
        ;(err as any).acpData = msg.error.data
        entry.reject(err)
      } else {
        entry.resolve(msg.result)
      }
      return
    }

    // Server -> Client request (e.g. session/request_permission)
    if (msg.id !== undefined && typeof msg.method === "string") {
      void this.handleServerRequest(msg.id, msg.method, msg.params)
      return
    }

    // Notification
    if (msg.method === "session/update" && msg.params?.update) {
      const sid = String(msg.params.sessionId ?? "")
      this.options.onUpdate?.(sid, msg.params.update as AcpSessionUpdate)
    }
  }

  private async handleServerRequest(id: number | string, method: string, params: any): Promise<void> {
    if (method === "session/request_permission") {
      try {
        const outcome: AcpPermissionOutcome = this.options.onPermissionRequest
          ? await this.options.onPermissionRequest(params as AcpPermissionRequestParams)
          : await this.fallbackAutoSelect(params)
        this.write({ jsonrpc: "2.0", id, result: { outcome } })
      } catch (err) {
        this.options.onLog?.("warn", "onPermissionRequest failed; auto-cancelling", {
          error: err instanceof Error ? err.message : String(err),
        })
        this.write({
          jsonrpc: "2.0",
          id,
          result: { outcome: { outcome: "cancelled" } },
        })
      }
      return
    }

    if (method === "elicitation/create") {
      let result: AcpElicitationResponse
      try {
        result = this.options.onElicitation
          ? await this.options.onElicitation((params ?? {}) as AcpElicitationRequestParams)
          : { action: "decline" }
      } catch (err) {
        this.options.onLog?.("warn", "onElicitation failed; cancelling", {
          error: err instanceof Error ? err.message : String(err),
        })
        result = { action: "cancel" }
      }
      this.write({ jsonrpc: "2.0", id, result })
      return
    }

    this.write({
      jsonrpc: "2.0",
      id,
      error: { code: -32601, message: `Unsupported client method: ${method}` },
    })
  }

  private async fallbackAutoSelect(params: AcpPermissionRequestParams): Promise<AcpPermissionOutcome> {
    const allow = selectAcpAllowOption(params?.options ?? [])
    if (allow) return { outcome: "selected", optionId: allow.optionId }
    return { outcome: "cancelled" }
  }

  private write(payload: unknown): boolean {
    if (
      this.closed ||
      this.proc.exitCode !== null ||
      this.proc.signalCode !== null ||
      !this.proc.stdin.writable ||
      (this.proc.stdin as unknown as { destroyed?: boolean }).destroyed
    ) {
      return false
    }
    try {
      let ok = true
      this.proc.stdin.write(`${JSON.stringify(payload)}\n`, (err) => {
        if (err) ok = false
      })
      return ok
    } catch {
      return false
    }
  }

  request<T = any>(method: string, params: unknown, timeoutMs?: number, signal?: AbortSignal): Promise<T> {
    if (this.closed) {
      return Promise.reject(new Error(`Cannot call ${method}: agy acp process is closed`))
    }
    if (signal?.aborted) {
      return Promise.reject(
        (signal.reason as Error | undefined) ?? new Error(`ACP request ${method} aborted`),
      )
    }
    const id = this.nextId++
    return new Promise<T>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined
      const onAbort = () => {
        if (this.pending.has(id)) {
          if (timer) clearTimeout(timer)
          this.pending.delete(id)
          try {
            signal?.removeEventListener("abort", onAbort)
          } catch {}
          reject(
            (signal?.reason as Error | undefined) ??
              new Error(`ACP request ${method} aborted`),
          )
        }
      }
      const cleanup = () => {
        if (timer) clearTimeout(timer)
        if (signal && onAbort) {
          try {
            signal.removeEventListener("abort", onAbort)
          } catch {}
        }
      }
      timer =
        timeoutMs && timeoutMs > 0
          ? setTimeout(() => {
              this.pending.delete(id)
              try {
                signal?.removeEventListener("abort", onAbort)
              } catch {}
              const err = new Error(`ACP request ${method} timed out after ${timeoutMs}ms`)
              ;(err as any).acpTimeout = true
              reject(err)
            }, timeoutMs)
          : undefined
      this.pending.set(id, { resolve, reject, timer, signal, onAbort })
      if (signal) {
        try {
          signal.addEventListener("abort", onAbort, { once: true })
        } catch {}
      }
      const ok = this.write({ jsonrpc: "2.0", id, method, params })
      if (!ok) {
        cleanup()
        this.pending.delete(id)
        if (this.proc.pid === undefined) {
          reject(new AgyNotFoundError(this.binary))
        } else {
          reject(new Error(`Cannot write ${method}: agy acp pipe is closed`))
        }
      }
    })
  }

  notify(method: string, params: unknown): void {
    this.write({ jsonrpc: "2.0", method, params })
  }

  async initialize(): Promise<any> {
    const res = await this.request(
      "initialize",
      {
        protocolVersion: 1,
        // Form elicitation makes agy send `ask_question` as `elicitation/create`,
        // which supports multiple questions, multi-select and typed answers.
        clientCapabilities: { elicitation: { form: {} } },
        clientInfo: { name: "acp-bridge", version: PLUGIN_VERSION },
      },
      15_000,
    )
    if (
      res &&
      typeof res === "object" &&
      res.agentCapabilities &&
      typeof res.agentCapabilities === "object"
    ) {
      this._agentCapabilities = res.agentCapabilities as AcpAgentCapabilities
    }
    const agentVersion = extractAcpAgentVersion(res)
    if (agentVersion) {
      this._agentVersion = agentVersion
    }
    return res
  }

  private launchSession(
    method: "session/new" | "session/resume" | "session/fork",
    params: AcpSessionLaunch & { readonly sessionId?: string },
    timeoutMs: number,
  ): Promise<any> {
    const append = params.systemPromptAppend?.trim()
    const payload = {
      ...(params.sessionId === undefined ? {} : { sessionId: params.sessionId }),
      cwd: params.cwd,
      mcpServers: params.mcpServers ? [...params.mcpServers] : [],
      ...(append && this.supportsSystemPromptAppend()
        ? { _meta: { antigravity: { systemPrompt: { append } } } }
        : {}),
    }
    return this.request(method, payload, timeoutMs).then((res) => {
      this.capturePlanTier(res)
      return res
    })
  }

  newSession(params: AcpSessionLaunch): Promise<any> {
    return this.launchSession("session/new", params, 30_000)
  }

  resumeSession(params: AcpSessionLaunch & { readonly sessionId: string }): Promise<any> {
    return this.launchSession("session/resume", params, 20_000)
  }

  forkSession(params: AcpSessionLaunch & { readonly sessionId: string }): Promise<any> {
    return this.launchSession("session/fork", params, 30_000)
  }

  setModel(sessionId: string, modelId: string): Promise<any> {
    return this.request("session/set_model", { sessionId, modelId }, 10_000)
  }

  async setMode(sessionId: string, modeId: string): Promise<any> {
    const result = await this.request("session/set_mode", { sessionId, modeId }, 10_000)
    if (!isModeAck(result, modeId)) throw new AcpModeAckError(modeId)
    return result
  }

  setConfigOption(sessionId: string, configId: string, value: string): Promise<any> {
    return this.request("session/set_config_option", { sessionId, configId, value }, 10_000)
  }

  /**
   * Explicit ACP authentication against the local `agy acp` server.
   * Uses the official `authenticate` method with `{ methodId }`:
   * explicit `ANTIGRAVITY_ACP_AUTH_METHOD` wins, else `GEMINI_API_KEY`
   * selects `gemini-api-key`, else thin consumer default `oauth-personal`.
   * Benign already-authenticated errors resolve `undefined` so cached/env
   * auth keeps working seamlessly. Unknown servers resolve `undefined`.
   */
  async authenticate(params?: AcpAuthenticateParams): Promise<any | undefined> {
    const rawMethod = params?.methodId
    const methodId =
      rawMethod && (KNOWN_AUTH_METHODS as readonly string[]).includes(rawMethod)
        ? rawMethod
        : resolveAcpAuthMethod()
    if (
      methodId === "gemini-api-key" &&
      !process.env.GEMINI_API_KEY?.trim() &&
      !params?.apiKey?.trim()
    ) {
      throw new Error(
        'ACP auth method "gemini-api-key" requires GEMINI_API_KEY to be set (or pass apiKey). Set GEMINI_API_KEY or choose another method via ANTIGRAVITY_ACP_AUTH_METHOD (oauth-personal | oauth-business | gemini-api-key | agent-platform).',
      )
    }
    const payload: any = { methodId }
    if (params?.apiKey) {
      payload._meta = { apiKey: params.apiKey }
    }
    try {
      const res = await this.request("authenticate", payload, 10_000)
      this.capturePlanTier(res)
      return res
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      if (/Method not found|Unsupported client method|-32601/.test(msg)) return undefined
      if (/already (authenticated|logged in|signed in)/i.test(msg)) return undefined
      throw err
    }
  }

  prompt(
    sessionId: string,
    prompt: readonly AcpContentBlock[],
    options?: { readonly signal?: AbortSignal; readonly timeoutMs?: number },
  ): Promise<AcpPromptResult> {
    return this.request("session/prompt", { sessionId, prompt }, options?.timeoutMs ?? 0, options?.signal)
  }

  notifyCancel(sessionId: string): void {
    this.notify("session/cancel", { sessionId })
  }

  cancel(sessionId: string): Promise<boolean> {
    const ok = this.write({ jsonrpc: "2.0", method: "session/cancel", params: { sessionId } })
    return Promise.resolve(ok)
  }

  killImmediate(): void {
    void this.stop("AcpProcess halted immediately", 500, false)
  }

  closeSession(sessionId: string): Promise<any> {
    return this.request("session/close", { sessionId }, 5_000).catch(() => undefined)
  }

  dispose(): Promise<void> {
    return this.stop("AcpProcess disposed", 1_500, true)
  }

  private stop(message: string, graceMs: number, endStdin: boolean): Promise<void> {
    if (this.disposePromise) return this.disposePromise
    this.closed = true
    this.failAllPending(new Error(message))
    if (this.hasExited() || this.proc.pid === undefined) {
      this.destroyStreams()
      return Promise.resolve()
    }

    this.disposePromise = new Promise<void>((resolve) => {
      const done = () => {
        clearTimeout(timer)
        this.proc.off("exit", done)
        this.proc.off("close", done)
        this.destroyStreams()
        resolve()
      }
      const timer = setTimeout(() => {
        if (!this.hasExited()) this.signalProcess("SIGKILL")
      }, graceMs)
      timer.unref?.()
      this.proc.once("exit", done)
      this.proc.once("close", done)
    })
    if (endStdin) {
      try {
        this.proc.stdin.end()
      } catch {}
    }
    this.signalProcess("SIGTERM")
    return this.disposePromise
  }
}

export async function discoverAcpModels(
  cwd: string,
  options?: { readonly binaryPath?: string },
): Promise<readonly AcpDiscoveredModel[]> {
  const proc = new AcpProcess({ cwd, binaryPath: options?.binaryPath })
  try {
    await proc.initialize()
    const sess = await proc.newSession({ cwd, mcpServers: [] })
    const catalog = buildModelCatalog(sess)
    if (sess?.sessionId) {
      await proc.closeSession(String(sess.sessionId))
    }
    return catalog
  } finally {
    await proc.dispose()
  }
}
