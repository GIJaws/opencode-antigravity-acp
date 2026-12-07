import { Database } from "bun:sqlite"
import { afterEach, describe, expect, test } from "bun:test"
import { Effect } from "effect"
import { mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import {
  readAgyLatestContextUsage,
  readAgyUsageBaselineMaxIdx,
  readAgyUsageDelta,
  readAgyUsageDeltaWithCursor,
} from "../src/agy-usage-db.js"
import {
  contextUsagePercent,
  contextUsageTone,
  formatContextPillSegment,
  formatContextSummary,
  formatTokenCount,
} from "../src/context-format.js"
import plugin from "../src/index.js"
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

function encodeGenMetadataBlob(usage: {
  readonly inputTokens?: number
  readonly outputTokens?: number
  readonly cachedReadTokens?: number
  readonly thoughtTokens?: number
}): Uint8Array {
  const fields: number[] = []
  if (usage.inputTokens !== undefined) fields.push(2 * 8, ...encodeVarint(usage.inputTokens))
  if (usage.outputTokens !== undefined) fields.push(3 * 8, ...encodeVarint(usage.outputTokens))
  if (usage.cachedReadTokens !== undefined) fields.push(5 * 8, ...encodeVarint(usage.cachedReadTokens))
  if (usage.thoughtTokens !== undefined) fields.push(9 * 8, ...encodeVarint(usage.thoughtTokens))
  const f1 = [4 * 8 + 2, ...encodeVarint(fields.length), ...fields]
  return new Uint8Array([1 * 8 + 2, ...encodeVarint(f1.length), ...f1])
}

const cleanups: Array<() => void | Promise<void>> = []

afterEach(async () => {
  while (cleanups.length > 0) await cleanups.pop()!()
  resetSharedCatalogForTests()
})

function createFakeCtx() {
  const store = new Map<string, string>()
  return {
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
      update: () => Effect.void,
      get: () => Effect.succeed({}),
      instructions: { entry: { list: () => Effect.succeed({ entries: [] }) } },
    },
    mcp: { list: () => Effect.succeed({}) },
  } as any
}

describe("context-format helpers", () => {
  test("formatTokenCount formats tokens compactly across ranges including 1MiB window", () => {
    expect(formatTokenCount(0)).toBe("0")
    expect(formatTokenCount(850)).toBe("850")
    expect(formatTokenCount(12_400)).toBe("12.4k")
    expect(formatTokenCount(12_000)).toBe("12k")
    expect(formatTokenCount(142_300)).toBe("142k")
    expect(formatTokenCount(1_048_576)).toBe("1M")
    expect(formatTokenCount(1_500_000)).toBe("1.5M")
    expect(formatTokenCount(2_000_000)).toBe("2M")
    expect(formatTokenCount(2_097_152)).toBe("2.1M")
  })

  test("formatContextPillSegment, formatContextSummary, and tones respect thresholds", () => {
    expect(formatContextPillSegment(null)).toBeNull()
    expect(
      formatContextPillSegment({ used: 0, size: 1_048_576, source: "usage_update", updatedAt: 1 }),
    ).toBeNull()

    const normal = { used: 142_000, size: 1_048_576, source: "usage_update" as const, updatedAt: 1 }
    expect(contextUsagePercent(normal)).toBe(13.5)
    expect(contextUsageTone(normal)).toBe("ok")
    expect(formatContextPillSegment(normal)).toBe("142k/1M (14%)")
    expect(formatContextSummary(normal)).toBe("142k / 1M · 13.5%")

    const high = { used: 800_000, size: 1_048_576, source: "usage_update" as const, updatedAt: 1 }
    expect(contextUsageTone(high)).toBe("low")

    const critical = { used: 960_000, size: 1_048_576, source: "gen_metadata" as const, updatedAt: 1 }
    expect(contextUsageTone(critical)).toBe("critical")

    const noSize = { used: 64_500, size: null, source: "usage_update" as const, updatedAt: 1 }
    expect(contextUsagePercent(noSize)).toBeNull()
    expect(formatContextPillSegment(noSize)).toBe("64.5k ctx")
    expect(formatContextSummary(noSize)).toBe("64.5k tokens")
  })
})

describe("A1 + A2: multi-step context semantics & live usage_update telemetry", () => {
  test("multi-step native-tool turn reports latest step input/cacheRead (not N-step sum) while preserving cumulative output/reasoning and live contextUsage", async () => {
    const dir = mkdtempSync(join(tmpdir(), "agy-multistep-a1-a2-"))
    const acpSid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    const db = new Database(join(dir, `${acpSid}.db`))
    db.exec("PRAGMA journal_mode=WAL; CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB);")
    const insert = db.prepare("INSERT INTO gen_metadata (idx, data) VALUES (?, ?)")
    cleanups.push(() => {
      db.close()
      rmSync(dir, { recursive: true, force: true })
    })

    const stateHistory: Array<{ busy: boolean; used: number | null; source: string | null }> = []
    let bridgeRef!: SessionBridgeManager
    const bridge = new SessionBridgeManager(
      createFakeCtx(),
      dir,
      (sid) => {
        const st = bridgeRef.getState(sid)
        stateHistory.push({
          busy: st.busy,
          used: st.contextUsage?.used ?? null,
          source: st.contextUsage?.source ?? null,
        })
      },
      {
        readPreamble: () => undefined,
        readUsageDbBaseline: (sid) => readAgyUsageBaselineMaxIdx(sid, { conversationsDir: dir }),
        readUsageDbDelta: (sid, baseline) => readAgyUsageDelta(sid, baseline, { conversationsDir: dir }),
        readUsageDbDeltaWithCursor: (sid, baseline) =>
          readAgyUsageDeltaWithCursor(sid, baseline, { conversationsDir: dir }),
        readLatestContextUsage: (sid) => readAgyLatestContextUsage(sid, { conversationsDir: dir }),
        createProc: (opts) =>
          ({
            isClosed: false,
            initialize: async () => ({}),
            authenticate: async () => undefined,
            newSession: async () => ({ sessionId: acpSid }),
            resumeSession: async () => ({ sessionId: acpSid }),
            setModel: async () => ({}),
            setMode: async () => ({}),
            closeSession: async () => ({}),
            notifyCancel: () => {},
            cancel: async () => true,
            dispose: async () => {},
            prompt: async (sid: string) => {
              // Simulate 5 internal native-tool steps whose cumulative cachedRead would
              // reach 1.5M (> 1M context window!) if summed, while actual occupancy is 310k.
              for (let i = 0; i < 5; i++) {
                const cached = 290_000 + i * 4_000
                const uncached = 4_000
                insert.run(
                  i,
                  encodeGenMetadataBlob({
                    inputTokens: uncached,
                    cachedReadTokens: cached,
                    outputTokens: 200,
                    thoughtTokens: 80,
                  }),
                )
                opts.onUpdate?.(sid, {
                  sessionUpdate: "usage_update",
                  used: cached + uncached,
                  size: 1_048_576,
                })
                opts.onUpdate?.(sid, {
                  sessionUpdate: "tool_call",
                  toolCallId: `tc_${i}`,
                  name: "read_file",
                  rawInput: { Path: `/tmp/file-${i}.ts` },
                })
                opts.onUpdate?.(sid, {
                  sessionUpdate: "tool_call_update",
                  toolCallId: `tc_${i}`,
                  status: "completed",
                  rawOutput: "ok",
                })
              }
              // agy acp returns the 5-step SUM in session/prompt RPC response!
              return {
                stopReason: "end_turn",
                usage: {
                  inputTokens: 20_000,
                  cachedReadTokens: 1_490_000,
                  outputTokens: 1_000,
                  thoughtTokens: 400,
                  totalTokens: 1_511_000,
                },
              }
            },
          }) as any,
      },
    )
    bridgeRef = bridge
    cleanups.push(() => bridge.disposeAll())

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "audit codebase" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-multistep" },
    } as any)
    const parts = await Array.fromAsync(res.stream)
    const finish = parts.find((p) => p.type === "finish")

    // A1: input/cacheRead is step 5 (4k + 306k = 310k), NOT 5-step sum (1.51M)!
    expect(finish?.usage.inputTokens.noCache).toBe(4_000)
    expect(finish?.usage.inputTokens.cacheRead).toBe(306_000)
    expect(finish?.usage.inputTokens.total).toBe(310_000)
    // Output & reasoning remain exact cumulative sums across all 5 steps
    expect(finish?.usage.outputTokens.total).toBe(1_000)
    expect(finish?.usage.outputTokens.reasoning).toBe(400)
    expect(finish?.usage.outputTokens.text).toBe(600)

    // A2: live usage_update pushed mid-turn while busy, then finalized with gen_metadata breakdown
    expect(stateHistory.some((h) => h.busy && h.source === "usage_update" && h.used === 294_000)).toBe(true)
    expect(stateHistory.some((h) => h.busy && h.source === "usage_update" && h.used === 310_000)).toBe(true)

    const finalState = bridge.getState("ses-multistep")
    expect(finalState.busy).toBe(false)
    expect(finalState.contextUsage).toMatchObject({
      used: 310_000,
      size: 1_048_576,
      inputTokens: 4_000,
      cachedReadTokens: 306_000,
      outputTokens: 1_000,
      source: "gen_metadata",
    })

    // Resetting session clears stale contextUsage cleanly
    await bridge.resetSession("ses-multistep")
    expect(bridge.getState("ses-multistep").contextUsage).toBeNull()
  })

  test("DB-less multi-step fallback caps cumulative RPC input tokens to observed usage_update.used", async () => {
    const bridge = new SessionBridgeManager(createFakeCtx(), "/tmp/agy-dbless-cap", undefined, {
      readPreamble: () => undefined,
      readUsageDbBaseline: () => -1,
      readUsageDbDelta: () => undefined,
      createProc: (opts) =>
        ({
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => undefined,
          newSession: async () => ({ sessionId: "acp-dbless" }),
          resumeSession: async () => ({ sessionId: "acp-dbless" }),
          setModel: async () => ({}),
          setMode: async () => ({}),
          closeSession: async () => ({}),
          notifyCancel: () => {},
          cancel: async () => true,
          dispose: async () => {},
          prompt: async (sid: string) => {
            opts.onUpdate?.(sid, {
              sessionUpdate: "tool_call",
              toolCallId: "tc_1",
              name: "read_file",
              rawInput: { Path: "/tmp/a.ts" },
            })
            opts.onUpdate?.(sid, {
              sessionUpdate: "tool_call_update",
              toolCallId: "tc_1",
              status: "completed",
              rawOutput: "ok",
            })
            opts.onUpdate?.(sid, {
              sessionUpdate: "usage_update",
              used: 150_000,
              size: 1_048_576,
            })
            return {
              stopReason: "end_turn",
              usage: {
                inputTokens: 150_000,
                cachedReadTokens: 1_350_000,
                outputTokens: 900,
                thoughtTokens: 300,
                totalTokens: 1_500_900,
              },
            }
          },
        }) as any,
    })
    cleanups.push(() => bridge.disposeAll())

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "go" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-dbless" },
    } as any)
    const parts = await Array.fromAsync(res.stream)
    const finish = parts.find((p) => p.type === "finish")

    expect(finish?.usage.inputTokens.total).toBe(150_000)
    expect(finish?.usage.inputTokens.noCache).toBe(15_000)
    expect(finish?.usage.inputTokens.cacheRead).toBe(135_000)
    expect(finish?.usage.outputTokens.total).toBe(900)
    expect(finish?.usage.outputTokens.reasoning).toBe(300)
  })

  test("index.ts wires AcpRpc stateChanged events when rpc registration provides events.emit", async () => {
    const emitted: Array<{ name: string; data: any }> = []
    let registeredHandlers: Record<string, (input: any) => Effect.Effect<any>> = {}
    const store = new Map<string, string>()

    const ctx = {
      location: { directory: "/tmp/acp-rpc-push-test" },
      storage: {
        get: (k: string) => Effect.succeed(store.get(k)),
        set: (k: string, v: string) => Effect.sync(() => { store.set(k, v) }),
        remove: (k: string) => Effect.sync(() => { store.delete(k) }),
      },
      provider: {
        transform: () => Effect.void,
        reload: () => Effect.void,
      },
      aisdk: { hook: () => Effect.void },
      session: {
        hook: () => Effect.void,
        update: () => Effect.void,
        get: () => Effect.succeed({}),
        messages: { create: () => Effect.void },
      },
      command: { transform: () => Effect.void },
      mcp: { transform: () => Effect.void, list: () => Effect.succeed({}) },
      rpc: {
        register: (_def: unknown, handlers: Record<string, (input: any) => Effect.Effect<any>>) => {
          registeredHandlers = handlers
          return Effect.succeed({
            events: {
              emit: (name: string, data: unknown) =>
                Effect.sync(() => {
                  emitted.push({ name, data })
                }),
            },
          })
        },
      },
      event: {
        subscribe: () => ({ pipe: () => Effect.void }),
      },
    } as any

    await Effect.runPromise(
      Effect.scoped(
        Effect.gen(function* () {
          yield* plugin.effect(ctx)
          const st = yield* registeredHandlers.setMode({ sessionID: "ses-rpc-evt", mode: "plan" })
          expect(st.mode).toBe("plan")
          expect(st.contextUsage).toBeNull()
        }),
      ),
    )

    // Allow forked emit fiber to flush
    await new Promise((r) => setTimeout(r, 10))
    expect(emitted.some((e) => e.name === "stateChanged" && e.data?.sessionID === "ses-rpc-evt" && e.data?.mode === "plan")).toBe(true)
  })
})
