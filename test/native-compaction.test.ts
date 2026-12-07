import { Database } from "bun:sqlite"
import { afterEach, describe, expect, test } from "bun:test"
import { Effect } from "effect"
import { mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import {
  MIN_AGY_NATIVE_COMPACT_VERSION,
  extractAcpAgentVersion,
  isAgyVersionAtLeast,
} from "../src/acp-client.js"
import {
  decodeAgyCheckpointSummary,
  readAgyCheckpointStepBaseline,
  readAgyLatestCheckpointSummary,
} from "../src/agy-usage-db.js"
import { resolvePluginConfig } from "../src/config.js"
import {
  hasCompactionCheckpointInPrompt,
  isCompactionCheckpointOnlyPrompt,
} from "../src/history-sanitizer.js"
import { SessionBridgeManager, resetSharedCatalogForTests } from "../src/session-bridge.js"

function encodeVarint(value: number): number[] {
  const bytes: number[] = []
  let v = value
  while (v >= 0x80) {
    bytes.push((v & 0x7f) | 0x80)
    v = Math.floor(v / 128)
  }
  bytes.push(v & 0x7f)
  return bytes
}

function encodeBytesField(fieldNumber: number, payload: readonly number[]): number[] {
  return [...encodeVarint(fieldNumber * 8 + 2), ...encodeVarint(payload.length), ...payload]
}

function encodeCheckpointPayload(summaryText: string, outerField = 30, innerField = 5): Uint8Array {
  const utf8 = Array.from(new TextEncoder().encode(summaryText))
  const inner = encodeBytesField(innerField, utf8)
  return new Uint8Array(encodeBytesField(outerField, inner))
}

function createFakeCtx() {
  const store = new Map<string, string>()
  const titleUpdates: string[] = []
  return {
    store,
    titleUpdates,
    ctx: {
      storage: {
        get: (k: string) => Effect.succeed(store.get(k)),
        set: (k: string, v: string) =>
          Effect.sync(() => {
            store.set(k, v)
          }),
        remove: (k: string) =>
          Effect.sync(() => {
            store.delete(k)
          }),
      },
      session: {
        update: (args: any) =>
          Effect.sync(() => {
            if (typeof args?.title === "string") titleUpdates.push(args.title)
          }),
        get: () => Effect.succeed({}),
        instructions: {
          entry: {
            list: () => Effect.succeed({ entries: [] }),
          },
        },
      },
      mcp: {
        list: () => Effect.succeed({}),
      },
    } as any,
  }
}

async function readAllParts(stream: ReadableStream<any>): Promise<any[]> {
  const reader = stream.getReader()
  const out: any[] = []
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    out.push(value)
  }
  return out
}

interface FakeProcHarness {
  readonly proc: any
  readonly prompts: Array<{ readonly sessionId: string; readonly text: string; readonly blocks: any[] }>
  readonly cancelled: string[]
  readonly closedSessions: string[]
  readonly newSessionCalls: number[]
  readonly resumeCalls: string[]
  emitUpdate(sessionId: string, update: Record<string, unknown>): void
}

function createFakeProc(
  opts: any,
  config: {
    readonly agentVersion?: string
    readonly availableCommands?: ReadonlyArray<{ readonly name: string; readonly description?: string }>
    readonly onPrompt?: (
      sessionId: string,
      blocks: any[],
      harness: FakeProcHarness,
    ) => Promise<any>
    readonly failResume?: boolean
  } = {},
): FakeProcHarness {
  let seq = 0
  let closed = false
  const prompts: FakeProcHarness["prompts"] = []
  const cancelled: string[] = []
  const closedSessions: string[] = []
  const newSessionCalls: number[] = []
  const resumeCalls: string[] = []

  const harness: FakeProcHarness = {
    proc: null,
    prompts,
    cancelled,
    closedSessions,
    newSessionCalls,
    resumeCalls,
    emitUpdate: (sessionId, update) => {
      opts.onUpdate?.(sessionId, update)
    },
  }

  const emitInitialCommands = (sid: string) => {
    if (config.availableCommands !== undefined) {
      opts.onUpdate?.(sid, {
        sessionUpdate: "available_commands_update",
        availableCommands: config.availableCommands,
      })
    }
  }

  const proc: any = {
    get isClosed() {
      return closed
    },
    get agentVersion() {
      return config.agentVersion
    },
    get planTier() {
      return null
    },
    supportsSystemPromptAppend: () => false,
    supportsSessionFork: () => false,
    supportsNativeCompactVersion: () =>
      isAgyVersionAtLeast(config.agentVersion, MIN_AGY_NATIVE_COMPACT_VERSION),
    initialize: async () => ({
      protocolVersion: 1,
      agentInfo: config.agentVersion
        ? { name: "Antigravity ACP Server", version: config.agentVersion }
        : { name: "Antigravity ACP Server" },
    }),
    authenticate: async () => undefined,
    newSession: async () => {
      seq++
      newSessionCalls.push(seq)
      const sid = `acp-sess-${seq}`
      emitInitialCommands(sid)
      return { sessionId: sid }
    },
    resumeSession: async (params: { sessionId: string }) => {
      resumeCalls.push(params.sessionId)
      if (config.failResume) {
        throw new Error("Session not found (-32002)")
      }
      emitInitialCommands(params.sessionId)
      return { sessionId: params.sessionId }
    },
    closeSession: async (sid: string) => {
      closedSessions.push(sid)
    },
    setModel: async () => {},
    setMode: async () => {},
    setConfigOption: async () => {},
    prompt: async (sessionId: string, blocks: any[]) => {
      const text = blocks
        .filter((b) => b?.type === "text" && typeof b.text === "string")
        .map((b) => b.text)
        .join("\n")
      prompts.push({ sessionId, text, blocks })
      if (config.onPrompt) {
        return config.onPrompt(sessionId, blocks, harness)
      }
      if (text.trim() === "/compact") {
        opts.onUpdate?.(sessionId, {
          sessionUpdate: "usage_update",
          used: 480_000,
          size: 500_000,
        })
        return {
          stopReason: "end_turn",
          usage: { inputTokens: 3000, cachedReadTokens: 470000, outputTokens: 500, thoughtTokens: 50 },
        }
      }
      opts.onUpdate?.(sessionId, {
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "ok" },
      })
      return {
        stopReason: "end_turn",
        usage: { inputTokens: 1200, cachedReadTokens: 0, outputTokens: 20, thoughtTokens: 0 },
      }
    },
    notifyCancel: (sid: string) => {
      cancelled.push(sid)
    },
    cancel: async (sid: string) => {
      cancelled.push(sid)
      return true
    },
    dispose: async () => {
      closed = true
    },
    killImmediate: () => {
      closed = true
    },
  }
  harness.proc = proc
  return harness
}

const tempDirs: string[] = []
afterEach(() => {
  resetSharedCatalogForTests()
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    try {
      rmSync(dir, { recursive: true, force: true })
    } catch {}
  }
})

describe("agy version gating and checkpoint summary decoding", () => {
  test("isAgyVersionAtLeast gates native /compact strictly at 1.3.5+", () => {
    expect(isAgyVersionAtLeast("1.3.4", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(false)
    expect(isAgyVersionAtLeast("1.2.99", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(false)
    expect(isAgyVersionAtLeast("0.9.0", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(false)
    expect(isAgyVersionAtLeast("1.3.5", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(true)
    expect(isAgyVersionAtLeast("v1.5.23", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(true)
    expect(isAgyVersionAtLeast("1.5.23-rc.1", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(true)
    expect(isAgyVersionAtLeast("2.0.0", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(true)
    expect(isAgyVersionAtLeast(undefined, MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(false)
    expect(isAgyVersionAtLeast("", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(false)
    expect(isAgyVersionAtLeast("dev", MIN_AGY_NATIVE_COMPACT_VERSION)).toBe(false)
  })

  test("extractAcpAgentVersion reads camelCase and snake_case initialize agentInfo", () => {
    expect(extractAcpAgentVersion({ agentInfo: { name: "Antigravity ACP Server", version: "1.5.23" } })).toBe(
      "1.5.23",
    )
    expect(extractAcpAgentVersion({ agent_info: { version: " 1.3.5 " } })).toBe("1.3.5")
    expect(extractAcpAgentVersion({ agentInfo: {} })).toBeUndefined()
    expect(extractAcpAgentVersion(null)).toBeUndefined()
  })

  test("reads native /compact checkpoint summary from agy steps SQLite (fast path & fallback path)", () => {
    const dir = mkdtempSync(join(tmpdir(), "agy-compact-db-"))
    tempDirs.push(dir)
    const acpSid = "5d34f4e6-f1e1-47d4-b945-6aae47d5a618"
    const db = new Database(join(dir, `${acpSid}.db`))
    try {
      db.run("CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER, step_payload BLOB)")
      db.run("INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)", [
        1,
        14,
        new Uint8Array([1, 2, 3]),
      ])
      expect(readAgyCheckpointStepBaseline(acpSid, { conversationsDir: dir })).toBe(-1)
      expect(readAgyLatestCheckpointSummary(acpSid, -1, { conversationsDir: dir })).toBeUndefined()

      // Insert native checkpoint (step_type=23) using verified root.f30.f5 path
      const payload1 = encodeCheckpointPayload("<summary>\n1. **Task Overview**\n   - Built feature A.\n</summary>")
      db.run("INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)", [3, 23, payload1])
      expect(readAgyCheckpointStepBaseline(acpSid, { conversationsDir: dir })).toBe(3)
      expect(readAgyLatestCheckpointSummary(acpSid, -1, { conversationsDir: dir })).toBe(
        "1. **Task Overview**\n   - Built feature A.",
      )
      // Nothing newer than baseline=3 yet
      expect(readAgyLatestCheckpointSummary(acpSid, 3, { conversationsDir: dir })).toBeUndefined()

      // Insert a newer checkpoint using shifted field numbers to verify fallback walk
      const payload2 = encodeCheckpointPayload("<summary>\nShifted field summary.\n</summary>", 42, 9)
      db.run("INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)", [7, 23, payload2])
      expect(decodeAgyCheckpointSummary(payload2)).toBe("Shifted field summary.")
      expect(readAgyLatestCheckpointSummary(acpSid, 3, { conversationsDir: dir })).toBe(
        "Shifted field summary.",
      )
    } finally {
      db.close()
    }
  })
})

describe("SessionBridgeManager native /compact integration and anti-loop protection", () => {
  test("idle compact invokes agy /compact on >=1.3.5, returns native summary, clears stale contextUsage, and deduplicates repeat calls", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness
    let nativeSummary: string | undefined
    let compactCount = 0

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      readCheckpointStepBaseline: () => 2,
      readLatestCheckpointSummary: (_sid, minIdx) => (minIdx === 2 ? nativeSummary : undefined),
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [
            { name: "goal", description: "Goal" },
            { name: "compact", description: "Compact" },
          ],
          onPrompt: async (sid, blocks, h) => {
            const text = blocks.map((b) => b.text).join("")
            if (text === "/compact") {
              compactCount++
              // Simulate agy pushing pre-compact usage_update & title during /compact
              h.emitUpdate(sid, { sessionUpdate: "usage_update", used: 485_000, size: 500_000 })
              h.emitUpdate(sid, { sessionUpdate: "session_info_update", title: "Should Be Ignored" })
              nativeSummary =
                compactCount === 1
                  ? "Native structured summary from agy /compact"
                  : "Second native summary"
              return { stopReason: "end_turn", usage: { inputTokens: 3000, cachedReadTokens: 480_000, outputTokens: 400 } }
            }
            h.emitUpdate(sid, { sessionUpdate: "usage_update", used: 475_000, size: 500_000 })
            h.emitUpdate(sid, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "done" } })
            return { stopReason: "end_turn", usage: { inputTokens: 475_000, outputTokens: 20 } }
          },
        })
        return harness.proc
      },
    })

    try {
      // Empty session without ACP history never spawns a proc
      const emptyRes = await bridge.compactSession("ses-empty", { fallbackSummary: "local empty" })
      expect(emptyRes).toEqual({ summary: "local empty", compactedNative: false })
      expect(harness).toBeUndefined()

      // Run a real turn first
      const model = bridge.createLanguageModel("gemini-4-neon")
      const { stream } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Do work" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-live" },
      } as any)
      await readAllParts(stream)
      expect(bridge.getState("ses-live").contextUsage?.used).toBe(475_000)

      // Idle compaction runs native /compact
      const res1 = await bridge.compactSession("ses-live", {
        modelID: "gemini-4-neon",
        fallbackSummary: "local fallback",
      })
      expect(res1).toEqual({
        summary: "Native structured summary from agy /compact",
        compactedNative: true,
      })
      expect(harness.prompts.map((p) => p.text)).toEqual(["Do work", "/compact"])
      // Stale pre-compact usage_update and title update during /compact were ignored, and contextUsage was cleared
      expect(bridge.getState("ses-live").contextUsage).toBeNull()
      expect(fake.titleUpdates).not.toContain("Should Be Ignored")

      // Immediate back-to-back compact with no new prompt is skipped (anti-loop)
      const res2 = await bridge.compactSession("ses-live", {
        modelID: "gemini-4-neon",
        fallbackSummary: "local fallback 2",
      })
      expect(res2).toEqual({ summary: "local fallback 2", compactedNative: false })
      expect(harness.prompts.map((p) => p.text)).toEqual(["Do work", "/compact"])

      // After a new user prompt, compact runs again
      const { stream: stream2 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Next task" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-live" },
      } as any)
      await readAllParts(stream2)

      nativeSummary = "Second native summary"
      const res3 = await bridge.compactSession("ses-live", {
        modelID: "gemini-4-neon",
        fallbackSummary: "local fallback 3",
      })
      expect(res3).toEqual({ summary: "Second native summary", compactedNative: true })
      expect(harness.prompts.map((p) => p.text)).toEqual(["Do work", "/compact", "Next task", "/compact"])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("mid-turn relay auto-compaction suppresses remaining turn overflow usage, defers /compact to turn end, and next turn awaits it", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness
    let finishMainPrompt!: () => void
    let releaseCompact!: () => void
    let compactStartedResolve!: () => void
    const compactStarted = new Promise<void>((r) => {
      compactStartedResolve = r
    })
    let dbStep = 0

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      readUsageDbBaseline: () => 0,
      readUsageDbDeltaWithCursor: (_sid, cursor) => {
        if (dbStep <= (cursor ?? 0)) return undefined
        return {
          maxIdx: dbStep,
          usage: {
            inputTokens: 3_000,
            cachedReadTokens: 468_000 + dbStep * 2_000,
            outputTokens: 200,
            thoughtTokens: 50,
            totalTokens: 471_200 + dbStep * 2_000,
          },
        }
      },
      readUsageDbDelta: (_sid, cursor) => {
        if (dbStep <= (cursor ?? 0)) return undefined
        return {
          inputTokens: 3_000,
          cachedReadTokens: 468_000 + dbStep * 2_000,
          outputTokens: 150,
          thoughtTokens: 30,
          totalTokens: 471_150 + dbStep * 2_000,
        }
      },
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [{ name: "compact" }],
          onPrompt: async (sid, blocks, h) => {
            const text = blocks.map((b) => b.text).join("")
            if (text === "/compact") {
              compactStartedResolve()
              await new Promise<void>((r) => {
                releaseCompact = r
              })
              return { stopReason: "end_turn" }
            }
            if (text === "Follow-up after compact") {
              h.emitUpdate(sid, {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "fresh-reply" },
              })
              return {
                stopReason: "end_turn",
                usage: { inputTokens: 12_000, cachedReadTokens: 0, outputTokens: 25, thoughtTokens: 0 },
              }
            }
            // Simulate a turn that invokes 2 sequential MCP relay calls before ending
            await new Promise((r) => setTimeout(r, 5))
            dbStep = 1
            const call1 = (bridge as any).handleIncomingMcpCall(
              "ses-relay",
              "execute",
              { code: "1" },
              new AbortController().signal,
            )
            await call1
            await new Promise((r) => setTimeout(r, 5))
            dbStep = 2
            const call2 = (bridge as any).handleIncomingMcpCall(
              "ses-relay",
              "execute",
              { code: "2" },
              new AbortController().signal,
            )
            await call2
            dbStep = 3
            await new Promise<void>((r) => {
              finishMainPrompt = r
            })
            h.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "all done" },
            })
            return { stopReason: "end_turn" }
          },
        })
        return harness.proc
      },
    })

    try {
      // Enable Code Mode and register `execute` tool in session snapshot so MCP relay exposes it
      await bridge.setCodeMode("ses-relay", true)
      bridge.updateContextSnapshot("ses-relay", {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Run code", input: { type: "object", properties: {} } },
        },
      })

      const model = bridge.createLanguageModel("gemini-4-neon")

      // Step 1: initial prompt emits tool-call #1 with full 471K context usage
      const { stream: s1 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Run multi-step task" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-relay" },
      } as any)
      const parts1 = await readAllParts(s1)
      const toolCall1 = parts1.find((p) => p.type === "tool-call")
      const finish1 = parts1.find((p) => p.type === "finish")
      expect(toolCall1?.toolName).toBe("execute")
      expect(finish1.finishReason.unified).toBe("tool-calls")
      expect(finish1.usage.inputTokens.noCache + finish1.usage.inputTokens.cacheRead).toBe(473_000)

      // OpenCode sees 473K >= 470K and triggers auto-compaction mid-turn!
      const midCompact = await bridge.compactSession("ses-relay", {
        modelID: "gemini-4-neon",
        fallbackSummary: "mid-turn local checkpoint",
      })
      expect(midCompact).toEqual({
        summary: "mid-turn local checkpoint",
        compactedNative: false,
        deferred: true,
      })
      // Must NOT have sent /compact yet while activeTurn is still running
      expect(harness.prompts.map((p) => p.text)).toEqual(["Run multi-step task"])

      // Step 2: OpenCode feeds tool-result #1 -> triggers tool-call #2.
      // Because suppression is active for the rest of this turn, reported inputTokens is 0
      // (preventing repeated auto-compaction on every tool call), while outputTokens is kept!
      const { stream: s2 } = await model.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "Run multi-step task" }] },
          {
            role: "assistant",
            content: [{ type: "tool-call", toolCallId: toolCall1.toolCallId, toolName: "execute", input: {} }],
          },
          {
            role: "tool",
            content: [{ type: "tool-result", toolCallId: toolCall1.toolCallId, toolName: "execute", output: { type: "text", value: "ok1" } }],
          },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-relay" },
      } as any)
      const parts2 = await readAllParts(s2)
      const toolCall2 = parts2.find((p) => p.type === "tool-call")
      const finish2 = parts2.find((p) => p.type === "finish")
      expect(toolCall2?.toolName).toBe("execute")
      expect(finish2.usage.inputTokens.total).toBe(0)
      expect(finish2.usage.inputTokens.cacheRead).toBe(0)
      expect(finish2.usage.outputTokens.total).toBe(200)
      // Live UI telemetry still reflects real context usage
      expect(bridge.getState("ses-relay").contextUsage?.used).toBe(475_000)

      // Step 3: OpenCode feeds tool-result #2 -> turn finishes (stop)
      const stream3Promise = model.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "Run multi-step task" }] },
          {
            role: "assistant",
            content: [{ type: "tool-call", toolCallId: toolCall2.toolCallId, toolName: "execute", input: {} }],
          },
          {
            role: "tool",
            content: [{ type: "tool-result", toolCallId: toolCall2.toolCallId, toolName: "execute", output: { type: "text", value: "ok2" } }],
          },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-relay" },
      } as any)
      const { stream: s3 } = await stream3Promise
      // Let the ACP prompt complete
      await new Promise((r) => setTimeout(r, 15))
      finishMainPrompt()
      const parts3 = await readAllParts(s3)
      const finish3 = parts3.find((p) => p.type === "finish")
      expect(finish3.finishReason.unified).toBe("stop")
      expect(finish3.usage.inputTokens.total).toBe(0)
      expect(finish3.usage.outputTokens.total).toBe(150)

      // Deferred native /compact automatically kicks off after turn stop!
      await compactStarted
      expect(harness.prompts.map((p) => p.text)).toEqual(["Run multi-step task", "/compact"])

      // A follow-up user turn arriving while /compact is still in flight awaits the barrier
      let followUpFinished = false
      const followUpPromise = model
        .doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "Follow-up after compact" }] }],
          headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-relay" },
        } as any)
        .then(async ({ stream }) => {
          const parts = await readAllParts(stream)
          followUpFinished = true
          return parts
        })

      await new Promise((r) => setTimeout(r, 25))
      expect(followUpFinished).toBe(false)
      expect(harness.prompts.map((p) => p.text)).toEqual(["Run multi-step task", "/compact"])

      // Release /compact -> follow-up prompt now proceeds cleanly
      releaseCompact()
      const followUpParts = await followUpPromise
      expect(followUpFinished).toBe(true)
      expect(followUpParts.some((p) => p.type === "text-delta" && p.delta === "fresh-reply")).toBe(true)
      expect(harness.prompts.map((p) => p.text)).toEqual([
        "Run multi-step task",
        "/compact",
        "Follow-up after compact",
      ])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("older agy (< 1.3.5) never receives /compact and rotates cleanly via softResetForHandoff", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.3.4",
        })
        return harness.proc
      },
    })

    try {
      const model = bridge.createLanguageModel("gemini-4-neon")
      const { stream: s1 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Turn 1 on old agy" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-old" },
      } as any)
      await readAllParts(s1)
      expect(harness.newSessionCalls).toEqual([1])

      const compactRes = await bridge.compactSession("ses-old", {
        modelID: "gemini-4-neon",
        fallbackSummary: "Old agy summary",
      })
      expect(compactRes).toEqual({ summary: "Old agy summary", compactedNative: false })
      // Must NEVER send "/compact" as a chat message to agy < 1.3.5
      expect(harness.prompts.some((p) => p.text === "/compact")).toBe(false)
      // Old ACP session was closed via softResetForHandoff on the same live proc
      expect(harness.closedSessions).toEqual(["acp-sess-1"])

      // Next turn opens a fresh ACP session on the same proc and preserves the compaction checkpoint
      const { stream: s2 } = await model.doStream({
        prompt: [
          {
            role: "user",
            content: [
              {
                type: "text",
                text: "<conversation-checkpoint>\n<summary>\nOld agy summary\n</summary>\n</conversation-checkpoint>\n\nContinue task",
              },
            ],
          },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-old" },
      } as any)
      await readAllParts(s2)
      expect(harness.newSessionCalls).toEqual([1, 2])
      expect(harness.prompts[1].sessionId).toBe("acp-sess-2")
      expect(harness.prompts[1].text).toContain("Old agy summary")
      expect(harness.prompts[1].text).toContain("Continue task")
    } finally {
      await bridge.disposeAll()
    }
  })

  test("available_commands_update without compact overrides >=1.3.5 version and avoids sending /compact", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          // Explicitly advertises commands WITHOUT "compact"
          availableCommands: [{ name: "plan" }, { name: "goal" }],
        })
        return harness.proc
      },
    })

    try {
      const model = bridge.createLanguageModel("gemini-4-neon")
      const { stream } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Hello" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-no-cmd" },
      } as any)
      await readAllParts(stream)

      const res = await bridge.compactSession("ses-no-cmd", {
        modelID: "gemini-4-neon",
        fallbackSummary: "Fallback without compact cmd",
      })
      expect(res).toEqual({ summary: "Fallback without compact cmd", compactedNative: false })
      expect(harness.prompts.map((p) => p.text)).toEqual(["Hello"])
      expect(harness.closedSessions).toEqual(["acp-sess-1"])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("idle compact resumes persisted acpSessionId when proc was parked/reloaded", async () => {
    const fake = createFakeCtx()
    fake.store.set("antigravity-acp:session:ses-persisted", "persisted-acp-99")
    let harness!: FakeProcHarness

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      readCheckpointStepBaseline: () => 5,
      readLatestCheckpointSummary: () => "Resumed native summary",
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [{ name: "compact" }],
        })
        return harness.proc
      },
    })

    try {
      const res = await bridge.compactSession("ses-persisted", {
        modelID: "gemini-4-neon",
        fallbackSummary: "fallback",
      })
      expect(res).toEqual({ summary: "Resumed native summary", compactedNative: true })
      expect(harness.resumeCalls).toEqual(["persisted-acp-99"])
      expect(harness.prompts.map((p) => ({ sid: p.sessionId, text: p.text }))).toEqual([
        { sid: "persisted-acp-99", text: "/compact" },
      ])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("native /compact failure backs off cleanly and cancels on timeout without breaking OpenCode compaction", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness
    let compactAttempts = 0

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      nativeCompactRetryCooldownMs: 60_000,
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [{ name: "compact" }],
          onPrompt: async (sid, blocks, h) => {
            const text = blocks.map((b) => b.text).join("")
            if (text === "/compact") {
              compactAttempts++
              const err: any = new Error("ACP request session/prompt timed out")
              err.acpTimeout = true
              throw err
            }
            h.emitUpdate(sid, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } })
            return { stopReason: "end_turn" }
          },
        })
        return harness.proc
      },
    })

    try {
      const model = bridge.createLanguageModel("gemini-4-neon")
      const { stream } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Start" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-fail" },
      } as any)
      await readAllParts(stream)

      const res1 = await bridge.compactSession("ses-fail", {
        modelID: "gemini-4-neon",
        fallbackSummary: "safe fallback 1",
      })
      expect(res1).toEqual({ summary: "safe fallback 1", compactedNative: false })
      expect(compactAttempts).toBe(1)
      expect(harness.cancelled).toEqual(["acp-sess-1"])

      // Second call within cooldown backs off without retrying /compact
      const res2 = await bridge.compactSession("ses-fail", {
        modelID: "gemini-4-neon",
        fallbackSummary: "safe fallback 2",
      })
      expect(res2).toEqual({ summary: "safe fallback 2", compactedNative: false })
      expect(compactAttempts).toBe(1)
    } finally {
      await bridge.disposeAll()
    }
  })

  test("mid-turn auto-compaction on older agy (< 1.3.5) suppresses overflow in-turn and rotates via softResetForHandoff on the next turn", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness
    let finishMainPrompt!: () => void
    let dbStep = 0

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      readUsageDbBaseline: () => 0,
      readUsageDbDeltaWithCursor: (_sid, cursor) => {
        if (dbStep <= (cursor ?? 0)) return undefined
        return {
          maxIdx: dbStep,
          usage: {
            inputTokens: 3_000,
            cachedReadTokens: 470_000,
            outputTokens: 100,
            thoughtTokens: 20,
            totalTokens: 473_100,
          },
        }
      },
      readUsageDbDelta: (_sid, cursor) => {
        if (dbStep <= (cursor ?? 0)) return undefined
        return {
          inputTokens: 3_000,
          cachedReadTokens: 472_000,
          outputTokens: 80,
          thoughtTokens: 10,
          totalTokens: 475_080,
        }
      },
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.3.4",
          onPrompt: async (sid, blocks, h) => {
            const text = blocks.map((b) => b.text).join("")
            if (text.includes("Next turn after old-agy compact")) {
              h.emitUpdate(sid, {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "rotated-ok" },
              })
              return { stopReason: "end_turn", usage: { inputTokens: 8_000, outputTokens: 15 } }
            }
            await new Promise((r) => setTimeout(r, 5))
            dbStep = 1
            const call1 = (bridge as any).handleIncomingMcpCall(
              "ses-old-relay",
              "execute",
              { code: "1" },
              new AbortController().signal,
            )
            await call1
            dbStep = 2
            await new Promise<void>((r) => {
              finishMainPrompt = r
            })
            h.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "turn1-done" },
            })
            return { stopReason: "end_turn" }
          },
        })
        return harness.proc
      },
    })

    try {
      await bridge.setCodeMode("ses-old-relay", true)
      bridge.updateContextSnapshot("ses-old-relay", {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Run code", input: { type: "object", properties: {} } },
        },
      })
      const model = bridge.createLanguageModel("gemini-4-neon")

      const { stream: s1 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Work on old agy" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-old-relay" },
      } as any)
      const parts1 = await readAllParts(s1)
      const tc1 = parts1.find((p) => p.type === "tool-call")
      expect(tc1?.toolName).toBe("execute")

      // Mid-turn compaction on agy 1.3.4 defers rotation instead of sending /compact
      const mid = await bridge.compactSession("ses-old-relay", {
        modelID: "gemini-4-neon",
        fallbackSummary: "Old agy mid-turn summary",
      })
      expect(mid).toEqual({ summary: "Old agy mid-turn summary", compactedNative: false, deferred: true })

      const { stream: s2 } = await model.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "Work on old agy" }] },
          {
            role: "assistant",
            content: [{ type: "tool-call", toolCallId: tc1.toolCallId, toolName: "execute", input: {} }],
          },
          {
            role: "tool",
            content: [{ type: "tool-result", toolCallId: tc1.toolCallId, toolName: "execute", output: { type: "text", value: "ok" } }],
          },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-old-relay" },
      } as any)
      await new Promise((r) => setTimeout(r, 15))
      finishMainPrompt()
      const parts2 = await readAllParts(s2)
      const finish2 = parts2.find((p) => p.type === "finish")
      expect(finish2.finishReason.unified).toBe("stop")
      expect(finish2.usage.inputTokens.total).toBe(0)
      expect(finish2.usage.outputTokens.total).toBe(80)
      expect(harness.prompts.some((p) => p.text === "/compact")).toBe(false)

      // Next turn rotates to a fresh ACP session and preserves the checkpoint summary
      const { stream: s3 } = await model.doStream({
        prompt: [
          {
            role: "user",
            content: [
              {
                type: "text",
                text: "<conversation-checkpoint>\n<summary>\nOld agy mid-turn summary\n</summary>\n</conversation-checkpoint>\n\nNext turn after old-agy compact",
              },
            ],
          },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-old-relay" },
      } as any)
      const parts3 = await readAllParts(s3)
      expect(parts3.some((p) => p.type === "text-delta" && p.delta === "rotated-ok")).toBe(true)
      expect(harness.closedSessions).toEqual(["acp-sess-1"])
      expect(harness.newSessionCalls).toEqual([1, 2])
      expect(harness.prompts.some((p) => p.text === "/compact")).toBe(false)
      expect(harness.prompts.at(-1)?.sessionId).toBe("acp-sess-2")
      expect(harness.prompts.at(-1)?.text).toContain("Old agy mid-turn summary")
    } finally {
      await bridge.disposeAll()
    }
  })

  test("proactively suppresses high input occupancy on intermediate tool-calls steps near contextLimit, while reporting real occupancy on finish=stop for clean idle /compact", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness
    let finishMainPrompt!: () => void
    let dbStep = 0

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      pluginConfig: resolvePluginConfig({ contextLimit: "500k" }, {}),
      readUsageDbBaseline: () => 0,
      readCheckpointStepBaseline: () => 5,
      readLatestCheckpointSummary: (_sid, minIdx) =>
        minIdx === 5 ? "Real native /compact checkpoint summary" : undefined,
      readUsageDbDeltaWithCursor: (_sid, cursor) => {
        if (dbStep <= (cursor ?? 0)) return undefined
        return {
          maxIdx: dbStep,
          usage: {
            inputTokens: 485_687,
            cachedReadTokens: 0,
            outputTokens: 2_514,
            thoughtTokens: 432,
            totalTokens: 488_201,
          },
        }
      },
      readUsageDbDelta: (_sid, cursor) => {
        if (dbStep <= (cursor ?? 0)) return undefined
        return {
          inputTokens: 3_200,
          cachedReadTokens: 486_000,
          outputTokens: 320,
          thoughtTokens: 90,
          totalTokens: 489_520,
        }
      },
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [{ name: "compact" }],
          onPrompt: async (sid, blocks, h) => {
            const text = blocks.map((b) => b.text).join("")
            if (text === "/compact") {
              return { stopReason: "end_turn" }
            }
            await new Promise((r) => setTimeout(r, 5))
            dbStep = 1
            const res = await (bridge as any).handleIncomingMcpCall(
              "ses-proactive-500k",
              "subagent",
              { description: "Analyze thread 1" },
              new AbortController().signal,
            )
            expect(res.isError).toBe(false)
            expect(res.content[0]?.text).toBe("spawned child ses-1")
            dbStep = 2
            await new Promise<void>((r) => {
              finishMainPrompt = r
            })
            h.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Dispatched analysis cleanly." },
            })
            return { stopReason: "end_turn" }
          },
        })
        return harness.proc
      },
    })

    try {
      await bridge.setCodeMode("ses-proactive-500k", true)
      bridge.updateContextSnapshot("ses-proactive-500k", {
        systemText: "",
        agent: "build",
        tools: {
          subagent: { description: "Spawn subagent", input: { type: "object", properties: {} } },
        },
      })
      const model = bridge.createLanguageModel("gemini-4-neon")

      // Step 1: 485.7k / 500k exceeds the proactive mid-turn ceiling (375k), so
      // finish=tool-calls reports inputTokens=0 (preventing mid-turn compaction),
      // preserves output/reasoning tokens, and still updates live UI contextUsage.
      const { stream: s1 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Analyze both JSON exports" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-proactive-500k" },
      } as any)
      const parts1 = await readAllParts(s1)
      const tc1 = parts1.find((p) => p.type === "tool-call")
      const fin1 = parts1.find((p) => p.type === "finish")
      expect(tc1?.toolName).toBe("subagent")
      expect(fin1.finishReason.unified).toBe("tool-calls")
      expect(fin1.usage.inputTokens).toEqual({
        total: 0,
        noCache: 0,
        cacheRead: 0,
        cacheWrite: 0,
      })
      expect(fin1.usage.outputTokens.total).toBe(2_514)
      expect(fin1.usage.outputTokens.reasoning).toBe(432)
      expect(bridge.getState("ses-proactive-500k").contextUsage?.used).toBe(485_687)

      // Step 2: OpenCode feeds tool-result normally (no mid-turn compaction!) and turn finishes cleanly
      const { stream: s2 } = await model.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "Analyze both JSON exports" }] },
          {
            role: "assistant",
            content: [{ type: "tool-call", toolCallId: tc1.toolCallId, toolName: "subagent", input: {} }],
          },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: tc1.toolCallId,
                toolName: "subagent",
                output: { type: "text", value: "spawned child ses-1" },
              },
            ],
          },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-proactive-500k" },
      } as any)
      await new Promise((r) => setTimeout(r, 15))
      finishMainPrompt()
      const parts2 = await readAllParts(s2)
      const fin2 = parts2.find((p) => p.type === "finish")
      expect(fin2.finishReason.unified).toBe("stop")
      // Real final-step context occupancy IS reported on finish=stop so OpenCode compacts while idle!
      expect(fin2.usage.inputTokens.noCache).toBe(3_200)
      expect(fin2.usage.inputTokens.cacheRead).toBe(486_000)
      expect(fin2.usage.outputTokens.total).toBe(320)
      expect(harness.cancelled).toEqual([])

      // Idle post-turn compaction runs native /compact cleanly and returns real structured summary
      const compactRes = await bridge.compactSession("ses-proactive-500k", {
        modelID: "gemini-4-neon",
        fallbackSummary: "ugly local fallback",
      })
      expect(compactRes).toEqual({
        summary: "Real native /compact checkpoint summary",
        compactedNative: true,
      })
      expect(harness.prompts.map((p) => p.text)).toEqual(["Analyze both JSON exports", "/compact"])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("restores proactively suppressed input occupancy on finish=stop even when no newer gen_metadata row lands", async () => {
    const fake = createFakeCtx()
    let harness!: FakeProcHarness
    let finishMainPrompt!: () => void
    let dbStep = 0

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      pluginConfig: resolvePluginConfig({ contextLimit: "500k" }, {}),
      readUsageDbBaseline: () => 0,
      readUsageDbDeltaWithCursor: (_sid, cursor) => {
        if (dbStep <= (cursor ?? 0)) return undefined
        return {
          maxIdx: dbStep,
          usage: {
            inputTokens: 485_000,
            cachedReadTokens: 0,
            outputTokens: 1_200,
            thoughtTokens: 300,
          },
        }
      },
      // Simulate no new gen_metadata row after cursor=1
      readUsageDbDelta: () => undefined,
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [{ name: "compact" }],
          onPrompt: async (sid, _blocks, h) => {
            await new Promise((r) => setTimeout(r, 5))
            dbStep = 1
            await (bridge as any).handleIncomingMcpCall(
              "ses-proactive-empty-tail",
              "execute",
              { code: "1" },
              new AbortController().signal,
            )
            await new Promise<void>((r) => {
              finishMainPrompt = r
            })
            h.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "done" },
            })
            // Multi-step RPC sum is intentionally inflated to verify we don't leak it
            return {
              stopReason: "end_turn",
              usage: { inputTokens: 970_000, outputTokens: 1_350, thoughtTokens: 340 },
            }
          },
        })
        return harness.proc
      },
    })

    try {
      await bridge.setCodeMode("ses-proactive-empty-tail", true)
      bridge.updateContextSnapshot("ses-proactive-empty-tail", {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object", properties: {} } } },
      })
      const model = bridge.createLanguageModel("gemini-4-neon")

      const { stream: s1 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-proactive-empty-tail" },
      } as any)
      const parts1 = await readAllParts(s1)
      const tc1 = parts1.find((p) => p.type === "tool-call")
      const fin1 = parts1.find((p) => p.type === "finish")
      expect(fin1.usage.inputTokens.total).toBe(0)
      expect(fin1.usage.outputTokens.total).toBe(1_200)

      const { stream: s2 } = await model.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "Go" }] },
          {
            role: "tool",
            content: [{ type: "tool-result", toolCallId: tc1.toolCallId, toolName: "execute", output: { type: "text", value: "ok" } }],
          },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-proactive-empty-tail" },
      } as any)
      await new Promise((r) => setTimeout(r, 15))
      finishMainPrompt()
      const parts2 = await readAllParts(s2)
      const fin2 = parts2.find((p) => p.type === "finish")
      expect(fin2.finishReason.unified).toBe("stop")
      expect(fin2.usage.inputTokens.noCache).toBe(485_000)
      expect(fin2.usage.inputTokens.total).toBe(485_000)
      // Only tail output beyond the already-emitted 1,200 is billed on finish=stop
      expect(fin2.usage.outputTokens.total).toBe(150)
      expect(fin2.usage.outputTokens.reasoning).toBe(40)
    } finally {
      await bridge.disposeAll()
    }
  })

  test("recovers completed relayed tool results when OpenCode v2 mid-turn compaction flattens tool-result parts into <conversation-checkpoint>", async () => {
    const fake = createFakeCtx()
    let sessionContextMessages: any[] = []
    fake.ctx.session.context = () => Effect.succeed(sessionContextMessages)

    let harness!: FakeProcHarness
    let finishMainPrompt!: () => void
    let receivedMcpResult: any
    let compactStartedResolve!: () => void
    const compactStarted = new Promise<void>((r) => {
      compactStartedResolve = r
    })

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [{ name: "compact" }],
          onPrompt: async (sid, blocks, h) => {
            const text = blocks.map((b) => b.text).join("")
            if (text === "/compact") {
              compactStartedResolve()
              return { stopReason: "end_turn" }
            }
            await new Promise((r) => setTimeout(r, 5))
            receivedMcpResult = await (bridge as any).handleIncomingMcpCall(
              "ses-v2-midcompact",
              "subagent",
              { description: "Analyze thread" },
              new AbortController().signal,
            )
            await new Promise<void>((r) => {
              finishMainPrompt = r
            })
            h.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Completed without duplicate spawn." },
            })
            return { stopReason: "end_turn" }
          },
        })
        return harness.proc
      },
    })

    try {
      await bridge.setCodeMode("ses-v2-midcompact", true)
      bridge.updateContextSnapshot("ses-v2-midcompact", {
        systemText: "",
        agent: "build",
        tools: {
          subagent: { description: "Spawn subagent", input: { type: "object", properties: {} } },
        },
      })
      const model = bridge.createLanguageModel("gemini-4-neon")

      // Step 1: emits relayed tool call
      const { stream: s1 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Analyze exports" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-v2-midcompact" },
      } as any)
      const parts1 = await readAllParts(s1)
      const tc1 = parts1.find((p) => p.type === "tool-call")
      expect(tc1?.toolName).toBe("subagent")

      // OpenCode executes the tool and persists its completed state before running compaction
      sessionContextMessages = [
        {
          id: "msg_asst_1",
          type: "assistant",
          content: [
            {
              type: "tool",
              id: tc1.toolCallId,
              name: "subagent",
              state: {
                status: "completed",
                input: { description: "Analyze thread" },
                content: [{ type: "text", text: "Subagent launched: ses_child_123" }],
              },
            },
          ],
        },
      ]

      // OpenCode runs mid-turn compaction (e.g. due to a large custom buffer)
      const midCompact = await bridge.compactSession("ses-v2-midcompact", {
        modelID: "gemini-4-neon",
        fallbackSummary: "mid-turn checkpoint",
      })
      expect(midCompact.deferred).toBe(true)

      // OpenCode inserts the compaction boundary (hiding msg_asst_1 from later context)
      // and calls doStream with ONLY a `<conversation-checkpoint>` user message (no role:"tool"!)
      sessionContextMessages = []
      const checkpointPrompt = [
        {
          role: "user" as const,
          content: [
            {
              type: "text" as const,
              text: "<conversation-checkpoint>\n<summary>\nmid-turn checkpoint\n</summary>\n<recent-context>\n[User]: Analyze exports\n[Assistant tool call]: subagent\n[Tool result]: Subagent launched: ses_child_123\n</recent-context>\n</conversation-checkpoint>",
            },
          ],
        },
      ]
      expect(hasCompactionCheckpointInPrompt(checkpointPrompt)).toBe(true)
      expect(isCompactionCheckpointOnlyPrompt(checkpointPrompt)).toBe(true)

      const { stream: s2 } = await model.doStream({
        prompt: checkpointPrompt,
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-v2-midcompact" },
      } as any)
      await new Promise((r) => setTimeout(r, 15))
      finishMainPrompt()
      const parts2 = await readAllParts(s2)

      // Existing turn continued seamlessly: tool result delivered, zero cancel, zero "Continue."!
      expect(receivedMcpResult).toEqual({
        content: [{ type: "text", text: "Subagent launched: ses_child_123" }],
        isError: false,
      })
      expect(harness.cancelled).toEqual([])
      expect(parts2.some((p) => p.type === "text-delta" && p.delta === "Completed without duplicate spawn.")).toBe(true)

      // Deferred native /compact now runs cleanly right after turn stop
      await compactStarted
      expect(harness.prompts.map((p) => p.text)).toEqual(["Analyze exports", "/compact"])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("delivers recovered mid-turn compaction tool result cleanly before steering when a new user message follows the checkpoint", async () => {
    const fake = createFakeCtx()
    let sessionContextMessages: any[] = []
    fake.ctx.session.context = () => Effect.succeed(sessionContextMessages)

    let harness!: FakeProcHarness
    let receivedMcpResult: any
    let prompt1Cancelled = false
    let releasePrompt1: (() => void) | undefined

    const bridge = new SessionBridgeManager(fake.ctx, "/tmp", undefined, {
      discoverModels: async () => [],
      readPreamble: () => undefined,
      createProc: (opts) => {
        harness = createFakeProc(opts, {
          agentVersion: "1.5.23",
          availableCommands: [{ name: "compact" }],
          onPrompt: async (sid, blocks, h) => {
            const text = blocks.map((b) => b.text).join("")
            if (text === "/compact") {
              return { stopReason: "end_turn" }
            }
            if (text === "Switch focus to file B") {
              h.emitUpdate(sid, {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "Switched to B." },
              })
              return { stopReason: "end_turn" }
            }
            await new Promise((r) => setTimeout(r, 5))
            receivedMcpResult = await (bridge as any).handleIncomingMcpCall(
              "ses-v2-midcompact-steer",
              "execute",
              { code: "return 42" },
              new AbortController().signal,
            )
            if (!prompt1Cancelled) {
              await new Promise<void>((r) => {
                releasePrompt1 = r
              })
            }
            return { stopReason: "cancelled" }
          },
        })
        const origCancel = harness.proc.cancel
        harness.proc.cancel = async (sid: string) => {
          const ok = await origCancel(sid)
          prompt1Cancelled = true
          releasePrompt1?.()
          return ok
        }
        return harness.proc
      },
    })

    try {
      await bridge.setCodeMode("ses-v2-midcompact-steer", true)
      bridge.updateContextSnapshot("ses-v2-midcompact-steer", {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object", properties: {} } } },
      })
      const model = bridge.createLanguageModel("gemini-4-neon")

      const { stream: s1 } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Analyze file A" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-v2-midcompact-steer" },
      } as any)
      const parts1 = await readAllParts(s1)
      const tc1 = parts1.find((p) => p.type === "tool-call")

      sessionContextMessages = [
        {
          id: "msg_asst_1",
          type: "assistant",
          content: [
            {
              type: "tool",
              id: tc1.toolCallId,
              name: "execute",
              state: {
                status: "completed",
                input: { code: "return 42" },
                content: [{ type: "text", text: "42" }],
              },
            },
          ],
        },
      ]

      await bridge.compactSession("ses-v2-midcompact-steer", {
        modelID: "gemini-4-neon",
        fallbackSummary: "mid-turn checkpoint",
      })
      sessionContextMessages = []

      const steerAfterCheckpointPrompt = [
        {
          role: "user" as const,
          content: [
            {
              type: "text" as const,
              text: "<conversation-checkpoint>\n<summary>\nmid-turn checkpoint\n</summary>\n</conversation-checkpoint>",
            },
          ],
        },
        {
          role: "user" as const,
          content: [{ type: "text" as const, text: "Switch focus to file B" }],
        },
      ]
      expect(hasCompactionCheckpointInPrompt(steerAfterCheckpointPrompt)).toBe(true)
      expect(isCompactionCheckpointOnlyPrompt(steerAfterCheckpointPrompt)).toBe(false)

      const { stream: s2 } = await model.doStream({
        prompt: steerAfterCheckpointPrompt,
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-v2-midcompact-steer" },
      } as any)
      const parts2 = await readAllParts(s2)

      // Recovered tool result was delivered cleanly (not failed with "Superseded by new prompt")
      expect(receivedMcpResult).toEqual({
        content: [{ type: "text", text: "42" }],
        isError: false,
      })
      expect(parts2.some((p) => p.type === "text-delta" && p.delta === "Switched to B.")).toBe(true)
      // Deferred /compact ran cleanly before the steered prompt, and only the steer text was sent
      expect(harness.prompts.map((p) => p.text)).toEqual([
        "Analyze file A",
        "/compact",
        "Switch focus to file B",
      ])
    } finally {
      await bridge.disposeAll()
    }
  })
})
