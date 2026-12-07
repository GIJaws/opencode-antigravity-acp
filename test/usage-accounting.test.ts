import type { LanguageModelV3CallOptions } from "@ai-sdk/provider"
import { Database } from "bun:sqlite"
import { afterEach, expect, test } from "bun:test"
import { Effect } from "effect"
import { mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { basename, join } from "node:path"
import type {
  AcpContentBlock,
  AcpMcpServer,
  AcpMcpServerHttp,
  AcpProcess,
  AcpPromptResult,
} from "../src/acp-client.js"
import {
  readAgyUsageBaselineMaxIdx,
  readAgyUsageDelta,
  readAgyUsageDeltaWithCursor,
} from "../src/agy-usage-db.js"
import { resetSharedCatalogForTests, SessionBridgeManager } from "../src/session-bridge.js"

type Usage = NonNullable<AcpPromptResult["usage"]>
const notFound = "NOT_FOUND (code 404): Requested entity was not found."
const beforeRetry = { inputTokens: 10_000, cachedReadTokens: 80_000, outputTokens: 100, thoughtTokens: 40 }
const afterRetry = { inputTokens: 5_000, cachedReadTokens: 95_000, outputTokens: 200, thoughtTokens: 60 }
const userPrompt: LanguageModelV3CallOptions["prompt"] = [
  { role: "user", content: [{ type: "text", text: "Go." }] },
]
const cleanups: Array<() => void | Promise<void>> = []

afterEach(async () => {
  while (cleanups.length > 0) await cleanups.pop()!()
  resetSharedCatalogForTests()
})

function encodeVarint(value: number): number[] {
  const bytes: number[] = []
  while (value >= 128) {
    bytes.push((value % 128) + 128)
    value = Math.floor(value / 128)
  }
  return [...bytes, value]
}

function openUsageDb() {
  const dir = mkdtempSync(join(tmpdir(), "acp-usage-accounting-"))
  const sid = basename(dir)
  const writer = new Database(join(dir, `${sid}.db`))
  cleanups.push(() => {
    writer.close()
    rmSync(dir, { recursive: true, force: true })
  })
  const options = { conversationsDir: dir }
  return {
    dir,
    sid,
    writer,
    options,
    createTable: () => writer.exec("CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB)"),
    insert(idx: number, usage: Usage) {
      const fields = [
        2 * 8, ...encodeVarint(usage.inputTokens ?? 0),
        3 * 8, ...encodeVarint(usage.outputTokens ?? 0),
        5 * 8, ...encodeVarint(usage.cachedReadTokens ?? 0),
        9 * 8, ...encodeVarint(usage.thoughtTokens ?? 0),
      ]
      // root.f1 -> GenerationMetadata.f4 -> ChatModelUsage
      const metadata = [34, ...encodeVarint(fields.length), ...fields]
      const blob = new Uint8Array([10, ...encodeVarint(metadata.length), ...metadata])
      writer.query("INSERT INTO gen_metadata VALUES (?, ?)").run(idx, blob)
    },
  }
}

function createBridge(
  db: ReturnType<typeof openUsageDb>,
  onPrompt: (call: {
    attempt: number
    emitText: (text: string) => void
    relay: () => Promise<void>
  }) => AcpPromptResult | Promise<AcpPromptResult>,
) {
  const store = new Map<string, string>()
  const ctx = {
    storage: {
      get: (key: string) => Effect.sync(() => store.get(key)),
      set: (key: string, value: string) =>
        Effect.sync(() => {
          store.set(key, value)
        }),
      remove: (key: string) =>
        Effect.sync(() => {
          store.delete(key)
        }),
    },
    session: { update: () => Effect.void, get: () => Effect.succeed({}) },
    mcp: { list: () => Effect.succeed({}) },
  } as ConstructorParameters<typeof SessionBridgeManager>[0]
  const promptCalls: Array<{ sid: string; blocks: readonly AcpContentBlock[] }> = []
  const bridge = new SessionBridgeManager(ctx, db.dir, undefined, {
    readPreamble: () => undefined,
    discoverAgyMcps: () => [],
    readUsageDbBaseline: (sid) => readAgyUsageBaselineMaxIdx(sid, db.options),
    readUsageDbDelta: (sid, baseline) => readAgyUsageDelta(sid, baseline, db.options),
    readUsageDbDeltaWithCursor: (sid, baseline) => readAgyUsageDeltaWithCursor(sid, baseline, db.options),
    createProc: (opts) => {
      let relayServer: AcpMcpServerHttp | undefined
      return {
        isClosed: false,
        initialize: async () => ({}),
        authenticate: async () => undefined,
        newSession: async (params: { mcpServers: readonly AcpMcpServer[] }) => {
          const server = params.mcpServers.find((server) => server.name === "oc")
          if (server && "url" in server) relayServer = server
          return { sessionId: db.sid }
        },
        resumeSession: async () => ({ sessionId: db.sid }),
        setModel: async () => ({}),
        setMode: async () => ({}),
        closeSession: async () => ({}),
        notifyCancel: () => {},
        cancel: async () => true,
        dispose: async () => {},
        prompt: async (sid: string, blocks: readonly AcpContentBlock[]) => {
          promptCalls.push({ sid, blocks })
          return onPrompt({
            attempt: promptCalls.length,
            emitText: (text) =>
              opts.onUpdate?.(sid, {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text },
              }),
            relay: async () => {
              if (!relayServer) throw new Error("Expected an OpenCode relay server")
              const response = await fetch(relayServer.url, {
                method: "POST",
                headers: {
                  "content-type": "application/json",
                  ...Object.fromEntries((relayServer.headers ?? []).map(({ name, value }) => [name, value])),
                },
                body: JSON.stringify({
                  jsonrpc: "2.0",
                  id: 1,
                  method: "tools/call",
                  params: { name: "execute", arguments: { code: "return 1" } },
                }),
              })
              expect(response.ok).toBe(true)
              expect(await response.json()).toMatchObject({ id: 1, result: { isError: false } })
            },
          })
        },
      } as unknown as AcpProcess
    },
  })
  cleanups.push(() => bridge.disposeAll())
  const sessionID = `ses-${db.sid}`
  const model = bridge.createLanguageModel("gemini-4-neon")
  return {
    bridge,
    sessionID,
    promptCalls,
    async stream(prompt = userPrompt, kind = "primary") {
      return (await model.doStream({
        prompt,
        headers: { "x-opencode-session-id": sessionID, "x-opencode-request-kind": kind },
      })).stream
    },
  }
}

test("404 continuation recovers both attempts when the first prompt response has no usage", async () => {
  const db = openUsageDb()
  db.createTable()
  const { stream, promptCalls } = createBridge(db, ({ attempt, emitText }) => {
    if (attempt === 1) {
      db.insert(0, beforeRetry)
      emitText(notFound)
      return { stopReason: "end_turn" }
    }
    db.insert(1, afterRetry)
    return { stopReason: "end_turn", usage: afterRetry }
  })

  const parts = await Array.fromAsync(await stream())
  expect(promptCalls).toHaveLength(2)
  expect(promptCalls[1]).toEqual({ sid: promptCalls[0].sid, blocks: [{ type: "text", text: "Continue." }] })
  // Context-window semantics: latest step input/cacheRead (5k + 95k), cumulative output/reasoning (300 / 100).
  expect(parts.find((part) => part.type === "finish")?.usage).toEqual({
    inputTokens: { total: 100_000, noCache: 5_000, cacheRead: 95_000, cacheWrite: 0 },
    outputTokens: { total: 300, reasoning: 100, text: 200 },
  })
})

test("all-zero RPC usage falls back to SQLite for primary requests", async () => {
  const db = openUsageDb()
  db.createTable()
  const { stream } = createBridge(db, () => {
    db.insert(0, { inputTokens: 12_000 })
    return {
      stopReason: "end_turn",
      usage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
        thoughtTokens: 0,
        totalTokens: 0,
      },
    }
  })

  const parts = await Array.fromAsync(await stream())
  expect(parts.find((part) => part.type === "finish")?.usage.inputTokens).toEqual({
    total: 12_000, noCache: 12_000, cacheRead: 0, cacheWrite: 0,
  })
})

test("404 after an intermediate relay step bills the SQLite cursor tail exactly once", async () => {
  const db = openUsageDb()
  db.writer.exec("PRAGMA journal_mode=WAL")
  db.createTable()
  db.insert(0, { inputTokens: 100_000, cachedReadTokens: 200_000, outputTokens: 90, thoughtTokens: 50 })
  const { bridge, sessionID, stream, promptCalls } = createBridge(db, async ({ attempt, emitText, relay }) => {
    if (attempt === 1) {
      db.insert(1, { inputTokens: 7_000, cachedReadTokens: 60_000, outputTokens: 70, thoughtTokens: 30 })
      await relay()
      db.insert(2, { inputTokens: 3_000, cachedReadTokens: 20_000, outputTokens: 30, thoughtTokens: 10 })
      emitText(notFound)
      return { stopReason: "end_turn" }
    }
    db.insert(3, afterRetry)
    return { stopReason: "end_turn", usage: afterRetry }
  })
  bridge.updateContextSnapshot(sessionID, {
    systemText: "",
    agent: "build",
    tools: { execute: { description: "Run JS", input: { type: "object" } } },
  })

  const intermediateParts = await Array.fromAsync(await stream())
  const toolCall = intermediateParts.find((part) => part.type === "tool-call")
  if (!toolCall) throw new Error("Expected a relayed tool call")
  const intermediate = intermediateParts.find((part) => part.type === "finish")
  expect(intermediate?.finishReason.unified).toBe("tool-calls")
  expect(intermediate?.usage).toEqual({
    inputTokens: { total: 67_000, noCache: 7_000, cacheRead: 60_000, cacheWrite: 0 },
    outputTokens: { total: 70, reasoning: 30, text: 40 },
  })

  const finalParts = await Array.fromAsync(await stream([
    ...userPrompt,
    {
      role: "tool",
      content: [{
        type: "tool-result",
        toolCallId: toolCall.toolCallId,
        toolName: toolCall.toolName,
        output: { type: "text", value: "1" },
      }],
    },
  ]))
  const final = finalParts.find((part) => part.type === "finish")
  expect(promptCalls).toHaveLength(2)
  expect(final?.finishReason.unified).toBe("stop")
  // Tail slice has idx=2 (3k/20k, out 30/10) and idx=3 (5k/95k, out 200/60):
  // latest-step input/cacheRead = idx=3 (5k + 95k = 100k), cumulative output = 230 (reasoning 70, text 160).
  expect(final?.usage).toEqual({
    inputTokens: { total: 100_000, noCache: 5_000, cacheRead: 95_000, cacheWrite: 0 },
    outputTokens: { total: 230, reasoning: 70, text: 160 },
  })

  if (!intermediate || !final) throw new Error("Expected both finish events")
  const dbTotal = readAgyUsageDelta(db.sid, 0, db.options)
  expect(dbTotal).toEqual({
    inputTokens: 5_000,
    cachedReadTokens: 95_000,
    cachedWriteTokens: 0,
    outputTokens: 300,
    thoughtTokens: 100,
    totalTokens: 100_300,
  })
  const first = intermediate.usage
  const last = final.usage
  expect(last.inputTokens.noCache).toBe(dbTotal!.inputTokens)
  expect(last.inputTokens.cacheRead).toBe(dbTotal!.cachedReadTokens)
  expect(first.outputTokens.total! + last.outputTokens.total!).toBe(dbTotal!.outputTokens)
  expect(first.outputTokens.reasoning! + last.outputTokens.reasoning!).toBe(dbTotal!.thoughtTokens)
  expect(first.outputTokens.text! + last.outputTokens.text!)
    .toBe(dbTotal!.outputTokens! - dbTotal!.thoughtTokens!)
})

test.each(["steered", "plugin_unloaded"])("%s during a pending 404 retry reads both attempts from SQLite", async (stopReason) => {
  const db = openUsageDb()
  db.createTable()
  const retryStarted = Promise.withResolvers<void>()
  const retryResult = Promise.withResolvers<AcpPromptResult>()
  const { bridge, sessionID, stream } = createBridge(db, ({ attempt, emitText }) => {
    if (attempt === 1) {
      db.insert(0, beforeRetry)
      emitText(notFound)
      return { stopReason: "end_turn", usage: beforeRetry }
    }
    db.insert(1, afterRetry)
    retryStarted.resolve()
    return retryResult.promise
  })

  const pendingParts = Array.fromAsync(await stream())
  try {
    await retryStarted.promise
    if (stopReason === "steered") await bridge.handleSteer(sessionID)
    else await bridge.disposeAll()
    const finish = (await pendingParts).find((part) => part.type === "finish")
    expect(finish?.finishReason.raw).toBe(stopReason)
    // Latest step input/cacheRead (5k + 95k) + cumulative output/reasoning across both attempts (300 / 100).
    expect(finish?.usage.inputTokens.noCache).toBe(5_000)
    expect(finish?.usage.inputTokens.cacheRead).toBe(95_000)
    expect(finish?.usage.outputTokens.total).toBe(300)
    expect(finish?.usage.outputTokens.reasoning).toBe(100)
  } finally {
    retryResult.resolve({ stopReason: "cancelled" })
  }
})

test("quota rejection on a 404 retry reads both attempts from SQLite", async () => {
  const db = openUsageDb()
  db.createTable()
  const { stream } = createBridge(db, ({ attempt, emitText }) => {
    if (attempt === 1) {
      db.insert(0, beforeRetry)
      emitText(notFound)
      return { stopReason: "end_turn", usage: beforeRetry }
    }
    db.insert(1, afterRetry)
    throw new Error("RESOURCE_EXHAUSTED (code 429)")
  })

  const finish = (await Array.fromAsync(await stream())).find((part) => part.type === "finish")
  expect(finish?.finishReason.raw).toBe("quota_cooldown")
  expect(finish?.usage.inputTokens.noCache).toBe(5_000)
  expect(finish?.usage.inputTokens.cacheRead).toBe(95_000)
  expect(finish?.usage.outputTokens.total).toBe(300)
  expect(finish?.usage.outputTokens.reasoning).toBe(100)
})

test("an existing database without gen_metadata supplies a baseline for the first step", () => {
  const db = openUsageDb()
  db.writer.exec("PRAGMA user_version = 1")
  const baseline = readAgyUsageBaselineMaxIdx(db.sid, db.options)
  expect(baseline).toBe(-1)
  db.createTable()
  db.insert(0, { inputTokens: 12_000 })
  expect(readAgyUsageDeltaWithCursor(db.sid, baseline, db.options)).toMatchObject({
    maxIdx: 0,
    usage: { inputTokens: 12_000 },
  })
})

test("SQLite BUSY on a database without WAL never bypasses an exclusive lock", () => {
  const db = openUsageDb()
  db.writer.exec("PRAGMA journal_mode = DELETE")
  db.createTable()
  db.insert(7, { inputTokens: 12_000 })
  expect(readAgyUsageBaselineMaxIdx(db.sid, db.options)).toBe(7)
  db.writer.exec("BEGIN EXCLUSIVE")
  try {
    expect(readAgyUsageBaselineMaxIdx(db.sid, db.options)).toBeUndefined()
  } finally {
    db.writer.exec("ROLLBACK")
  }
  expect(readAgyUsageBaselineMaxIdx(db.sid, db.options)).toBe(7)
})
