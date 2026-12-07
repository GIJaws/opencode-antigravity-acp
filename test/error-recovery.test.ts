import { describe, expect, test } from "bun:test"
import { Effect } from "effect"
import type {
  AcpContentBlock,
  AcpProcessOptions,
  AcpPromptResult,
  AcpSessionUpdate,
} from "../src/acp-client.js"
import {
  ACP_PROVIDER_ID,
  API_ERROR_ABORT_PATTERN,
  TEXT_ONLY_HANDOFF_HEADER,
  TRAJECTORY_DESYNC_ERROR_PATTERN,
  TRANSIENT_NOT_FOUND_404_PATTERN,
  advanceStreamTextState,
  createStreamTextState,
  extractTrajectoryDesyncChunk,
  extractUpstreamApiErrorChunk,
  isNonRetryableAcpError,
  isSyntheticRestartAfterError,
  isTransientNotFound404Chunk,
} from "../src/history-sanitizer.js"
import { SessionBridgeManager } from "../src/session-bridge.js"

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

async function readAllParts(stream: ReadableStream<any>): Promise<any[]> {
  const reader = stream.getReader()
  const out: any[] = []
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    out.push(value)
  }
  return out
}

async function waitUntil(pred: () => boolean, timeoutMs = 1500): Promise<void> {
  const start = Date.now()
  while (!pred()) {
    if (Date.now() - start > timeoutMs) {
      throw new Error(`waitUntil timed out after ${timeoutMs}ms`)
    }
    await new Promise((r) => setTimeout(r, 5))
  }
}

function makeMockCtx() {
  const store = new Map<string, any>()
  const ctx: any = {
    location: { directory: "/tmp/acp-recovery-test" },
    options: {},
    storage: {
      get: (key: string) => Effect.sync(() => store.get(key)),
      set: (key: string, val: any) =>
        Effect.sync(() => {
          store.set(key, val)
        }),
      remove: (key: string) =>
        Effect.sync(() => {
          store.delete(key)
        }),
    },
    session: {
      get: () => Effect.succeed({ location: { directory: "/tmp/acp-recovery-test" } }),
      update: () => Effect.void,
      synthetic: () => Effect.succeed({}),
      hook: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    permission: {
      assert: () => Effect.void,
    },
    provider: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
      reload: () => Effect.void,
    },
    aisdk: {
      hook: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    rpc: {
      register: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    event: {
      subscribe: () => ({ pipe: () => Effect.void }),
    },
    mcp: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    command: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
  }
  return { ctx, store }
}

interface FakeProcHandle {
  readonly proc: any
  readonly opts: AcpProcessOptions
  readonly promptCalls: Array<{
    readonly sid: string
    readonly blocks: readonly AcpContentBlock[]
    readonly settle: ReturnType<typeof deferred<AcpPromptResult>>
  }>
  readonly cancelCalls: string[]
  readonly notifyCancelCalls: string[]
  readonly closeSessionCalls: string[]
  readonly newSessionIds: string[]
  readonly emitUpdate: (sid: string, update: AcpSessionUpdate) => void
}

function createFakeProcFactory(options: {
  readonly onPrompt?: (
    handle: FakeProcHandle,
    callIndex: number,
    sid: string,
    blocks: readonly AcpContentBlock[],
    settle: ReturnType<typeof deferred<AcpPromptResult>>,
  ) => void
  readonly autoSettleOnCancel?: boolean
} = {}) {
  const handles: FakeProcHandle[] = []
  let sessionSeq = 0

  const createProc = (opts: AcpProcessOptions) => {
    const promptCalls: FakeProcHandle["promptCalls"] = []
    const cancelCalls: string[] = []
    const notifyCancelCalls: string[] = []
    const closeSessionCalls: string[] = []
    const newSessionIds: string[] = []

    const proc: any = {
      isClosed: false,
      disposed: false,
      agentCapabilities: undefined,
      async initialize() {
        return { protocolVersion: 1, agentCapabilities: {} }
      },
      async authenticate() {
        return {}
      },
      async newSession() {
        const sid = `acp-sess-${++sessionSeq}`
        newSessionIds.push(sid)
        return { sessionId: sid, models: { availableModels: [] } }
      },
      async resumeSession(sid: string) {
        return { sessionId: sid, models: { availableModels: [] } }
      },
      async setMode() {
        return {}
      },
      async setModel() {
        return {}
      },
      async setConfigOption() {
        return {}
      },
      prompt(sid: string, blocks: readonly AcpContentBlock[]) {
        const settle = deferred<AcpPromptResult>()
        const callIndex = promptCalls.length
        promptCalls.push({ sid, blocks, settle })
        options.onPrompt?.(handle, callIndex, sid, blocks, settle)
        return settle.promise
      },
      notifyCancel(sid: string) {
        notifyCancelCalls.push(sid)
        if (options.autoSettleOnCancel) {
          const latest = promptCalls[promptCalls.length - 1]
          latest?.settle.resolve({ stopReason: "cancelled" })
        }
      },
      async cancel(sid: string) {
        cancelCalls.push(sid)
        if (options.autoSettleOnCancel) {
          const latest = promptCalls[promptCalls.length - 1]
          latest?.settle.resolve({ stopReason: "cancelled" })
        }
        return true
      },
      async closeSession(sid: string) {
        closeSessionCalls.push(sid)
        return {}
      },
      async dispose() {
        this.isClosed = true
        this.disposed = true
      },
      killImmediate() {
        this.isClosed = true
        this.disposed = true
      },
    }

    const handle: FakeProcHandle = {
      proc,
      opts,
      promptCalls,
      cancelCalls,
      notifyCancelCalls,
      closeSessionCalls,
      newSessionIds,
      emitUpdate(sid: string, update: AcpSessionUpdate) {
        opts.onUpdate?.(sid, update)
      },
    }
    handles.push(handle)
    return proc
  }

  return { handles, createProc }
}

function collectText(parts: readonly any[]): string {
  return parts
    .filter((p) => p.type === "text-delta")
    .map((p) => p.delta)
    .join("")
}

describe("error pattern classifiers", () => {
  test("TRANSIENT_NOT_FOUND_404_PATTERN matches transient 404 chunks without tripping API_ERROR_ABORT_PATTERN", () => {
    const sample = "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n"
    expect(TRANSIENT_NOT_FOUND_404_PATTERN.test(sample)).toBe(true)
    expect(API_ERROR_ABORT_PATTERN.test(sample)).toBe(false)
    expect(TRAJECTORY_DESYNC_ERROR_PATTERN.test(sample)).toBe(false)
    expect(TRANSIENT_NOT_FOUND_404_PATTERN.test("HTTP 404 file not found")).toBe(false)
  })

  test("TRAJECTORY_DESYNC_ERROR_PATTERN matches both pending and non-pending step desyncs and ignores false positives", () => {
    expect(
      TRAJECTORY_DESYNC_ERROR_PATTERN.test(
        "⚠ agent executor error: expected pending tool step at index 140, got status CORTEX_STEP_STATUS_RUNNING",
      ),
    ).toBe(true)
    expect(
      TRAJECTORY_DESYNC_ERROR_PATTERN.test(
        "⚠ agent executor error: expected pending tool step at index 305, got status CORTEX_STEP_STATUS_DONE",
      ),
    ).toBe(true)
    expect(
      TRAJECTORY_DESYNC_ERROR_PATTERN.test(
        "⚠ agent executor error: expected tool step at index 222, got CORTEX_STEP_TYPE_PLANNER_RESPONSE",
      ),
    ).toBe(true)
    expect(
      TRAJECTORY_DESYNC_ERROR_PATTERN.test("throw new Error('unexpected executor error')"),
    ).toBe(false)
  })
})

describe("contextual toolFallback for finishUnconfirmedNativeTools", () => {
  test("disposeAll() reports plugin reload interruption rather than missing ACP status", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "run pwd" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-dispose-tool" },
    } as any)

    const readerPromise = readAllParts(res.stream)
    await waitUntil(() => handles[0]?.promptCalls.length === 1)
    const h = handles[0]
    const sid = h.promptCalls[0].sid

    h.emitUpdate(sid, {
      sessionUpdate: "tool_call",
      toolCallId: "call-reload-1",
      name: "run_command",
      status: "in_progress",
      rawInput: { CommandLine: "sleep 10" },
    })

    await bridge.disposeAll()
    const parts = await readerPromise
    const toolResult = parts.find((p) => p.type === "tool-result" && p.toolCallId === "call-reload-1")
    expect(toolResult).toMatchObject({
      toolCallId: "call-reload-1",
      toolName: "bash",
      isError: true,
      result: {
        status: "cancelled",
        message: "Tool call interrupted by plugin reload.",
      },
    })
    expect(toolResult.result.message).not.toContain("ACP did not report a final status")
  })

  test("API/quota halt in streaming agent_message_chunk reports upstream API/quota interruption", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory({ autoSettleOnCancel: true })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "check status" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-stream-quota-tool" },
    } as any)

    const readerPromise = readAllParts(res.stream)
    await waitUntil(() => handles[0]?.promptCalls.length === 1)
    const h = handles[0]
    const sid = h.promptCalls[0].sid

    h.emitUpdate(sid, {
      sessionUpdate: "tool_call",
      toolCallId: "call-quota-stream-1",
      name: "run_command",
      status: "in_progress",
      rawInput: { CommandLine: "echo hi" },
    })
    h.emitUpdate(sid, {
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)" },
    })

    const parts = await readerPromise
    const toolResult = parts.find(
      (p) => p.type === "tool-result" && p.toolCallId === "call-quota-stream-1",
    )
    expect(toolResult).toMatchObject({
      toolCallId: "call-quota-stream-1",
      toolName: "bash",
      isError: true,
      result: {
        status: "cancelled",
        message: "Tool call interrupted: turn halted on upstream API/quota error.",
      },
    })
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("quota_cooldown")
    await bridge.disposeAll()
  })

  test("API/quota halt in session/prompt error catch reports upstream API/quota interruption", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "check auth" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-catch-api-tool" },
    } as any)

    const readerPromise = readAllParts(res.stream)
    await waitUntil(() => handles[0]?.promptCalls.length === 1)
    const h = handles[0]
    const sid = h.promptCalls[0].sid

    h.emitUpdate(sid, {
      sessionUpdate: "tool_call",
      toolCallId: "call-api-catch-1",
      name: "run_command",
      status: "in_progress",
      rawInput: { CommandLine: "echo hi" },
    })
    h.promptCalls[0].settle.reject(new Error("PERMISSION_DENIED (code 403): forbidden"))

    const parts = await readerPromise
    const toolResult = parts.find(
      (p) => p.type === "tool-result" && p.toolCallId === "call-api-catch-1",
    )
    expect(toolResult).toMatchObject({
      toolCallId: "call-api-catch-1",
      toolName: "bash",
      isError: true,
      result: {
        status: "cancelled",
        message: "Tool call interrupted: turn halted on upstream API/quota error.",
      },
    })
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("api_error_halted")
    await bridge.disposeAll()
  })

  test("genuine missing tool_call_update in finalizeTurnStop still emits default unknown fallback", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "orphan tool" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-orphan-tool" },
    } as any)

    const readerPromise = readAllParts(res.stream)
    await waitUntil(() => handles[0]?.promptCalls.length === 1)
    const h = handles[0]
    const sid = h.promptCalls[0].sid

    h.emitUpdate(sid, {
      sessionUpdate: "tool_call",
      toolCallId: "call-orphan-1",
      name: "run_command",
      status: "in_progress",
      rawInput: { CommandLine: "echo orphan" },
    })
    h.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

    const parts = await readerPromise
    const toolResult = parts.find((p) => p.type === "tool-result" && p.toolCallId === "call-orphan-1")
    expect(toolResult).toMatchObject({
      toolCallId: "call-orphan-1",
      toolName: "bash",
      isError: true,
      result: {
        status: "unknown",
        message: "ACP did not report a final status for this tool call.",
      },
    })
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("end_turn")
    await bridge.disposeAll()
  })
})

describe("bounded 1x auto-continuation on transient NOT_FOUND (code 404)", () => {
  test("auto-continues once with 'Continue.' on the same live acpSessionId, streams seamlessly, accumulates usage, and never trips cooldown", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory({
      onPrompt(handle, callIndex, sid, _blocks, settle) {
        queueMicrotask(() => {
          if (callIndex === 0) {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Working on step 1..." },
            })
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: {
                type: "text",
                text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
              },
            })
            settle.resolve({
              stopReason: "end_turn",
              usage: {
                inputTokens: 100,
                outputTokens: 20,
                cachedReadTokens: 30,
                thoughtTokens: 5,
                totalTokens: 120,
              },
            })
          } else if (callIndex === 1) {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Continued and finished!" },
            })
            settle.resolve({
              stopReason: "end_turn",
              usage: {
                inputTokens: 150,
                outputTokens: 30,
                cachedReadTokens: 60,
                thoughtTokens: 10,
                totalTokens: 180,
              },
            })
          }
        })
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Do the work" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-404-happy" },
    } as any)

    const parts = await readAllParts(res.stream)
    const h = handles[0]
    expect(handles).toHaveLength(1)
    expect(h.newSessionIds).toHaveLength(1)
    expect(h.closeSessionCalls).toHaveLength(0)
    expect(h.promptCalls).toHaveLength(2)
    expect(h.promptCalls[1].sid).toBe(h.promptCalls[0].sid)
    expect(h.promptCalls[1].blocks).toEqual([{ type: "text", text: "Continue." }])

    const fullText = collectText(parts)
    expect(fullText).toContain("Working on step 1...")
    expect(fullText).toContain("Continued and finished!")

    const finish = parts.find((p) => p.type === "finish")
    expect(finish?.finishReason).toEqual({ unified: "stop", raw: "end_turn" })
    // Context-window semantics (ClaudeAISDK): latest attempt's input/cacheRead, cumulative output/reasoning.
    expect(finish?.usage.inputTokens.total).toBe(150)
    expect(finish?.usage.inputTokens.cacheRead).toBe(60)
    expect(finish?.usage.inputTokens.noCache).toBe(90)
    expect(finish?.usage.outputTokens.total).toBe(50)
    expect(finish?.usage.outputTokens.reasoning).toBe(15)
    expect(finish?.usage.outputTokens.text).toBe(35)

    expect(bridge.isCircuitOpenForModel("gemini-4-neon")).toBe(false)
    const state = bridge.getState("ses-404-happy")
    expect(state.acpSessionId).toBe(h.promptCalls[0].sid)
    expect(state.cooldownUntil).toBeNull()
    expect((bridge as any).sessions.get("ses-404-happy")?.settlingPrompt).toBeUndefined()
    await bridge.disposeAll()
  })

  test("strictly caps auto-continuation at 1 retry and never loops on a 2nd 404", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory({
      onPrompt(handle, _callIndex, sid, _blocks, settle) {
        queueMicrotask(() => {
          handle.emitUpdate(sid, {
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
            },
          })
          settle.resolve({ stopReason: "end_turn" })
        })
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Double 404" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-404-double" },
    } as any)

    const parts = await readAllParts(res.stream)
    expect(handles[0].promptCalls).toHaveLength(2)
    expect(handles[0].promptCalls[1].blocks).toEqual([{ type: "text", text: "Continue." }])
    expect(parts.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    })
    expect(bridge.isCircuitOpenForModel("gemini-4-neon")).toBe(false)
    await bridge.disposeAll()
  })

  test("does not auto-retry on 404 if user steered or aborted the turn", async () => {
    // 1. Steer during attempt 1
    {
      const { ctx } = makeMockCtx()
      const { handles, createProc } = createFakeProcFactory()
      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
        createProc,
        readPreamble: () => undefined,
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      const res = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Steer me" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-404-steer" },
      } as any)
      const readerPromise = readAllParts(res.stream)

      await waitUntil(() => handles[0]?.promptCalls.length === 1)
      const h = handles[0]
      const sid = h.promptCalls[0].sid
      h.emitUpdate(sid, {
        sessionUpdate: "agent_message_chunk",
        content: {
          type: "text",
          text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
        },
      })
      await bridge.handleSteer("ses-404-steer")
      h.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

      const parts = await readerPromise
      expect(h.promptCalls).toHaveLength(1)
      expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("steered")
      await bridge.disposeAll()
    }

    // 2. Abort via AbortSignal during attempt 1
    {
      const { ctx } = makeMockCtx()
      const { handles, createProc } = createFakeProcFactory()
      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
        createProc,
        readPreamble: () => undefined,
      })

      const ac = new AbortController()
      const lm = bridge.createLanguageModel("gemini-4-neon")
      const res = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Abort me" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-404-abort" },
        abortSignal: ac.signal,
      } as any)
      const readerPromise = readAllParts(res.stream)

      await waitUntil(() => handles[0]?.promptCalls.length === 1)
      const h = handles[0]
      const sid = h.promptCalls[0].sid
      h.emitUpdate(sid, {
        sessionUpdate: "agent_message_chunk",
        content: {
          type: "text",
          text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
        },
      })
      ac.abort()
      await waitUntil(() => h.cancelCalls.length === 1)
      h.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

      const parts = await readerPromise
      expect(h.promptCalls).toHaveLength(1)
      expect(parts.some((p) => p.type === "error")).toBe(true)
      await bridge.disposeAll()
    }
  })

  test("abortSignal and handleSteer wire cleanly to the retried continuation prompt", async () => {
    // Steer during attempt 2 cancels attempt 2 cleanly
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Steer on retry" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-404-retry-steer" },
    } as any)
    const readerPromise = readAllParts(res.stream)

    await waitUntil(() => handles[0]?.promptCalls.length === 1)
    const h = handles[0]
    const sid = h.promptCalls[0].sid

    h.emitUpdate(sid, {
      sessionUpdate: "agent_message_chunk",
      content: {
        type: "text",
        text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
      },
    })
    h.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

    await waitUntil(() => h.promptCalls.length === 2)
    expect(h.promptCalls[1].blocks).toEqual([{ type: "text", text: "Continue." }])

    // Steer while attempt 2 is in flight
    await bridge.handleSteer("ses-404-retry-steer")
    expect(h.cancelCalls).toEqual([sid])
    h.promptCalls[1].settle.resolve({ stopReason: "cancelled" })

    const parts = await readerPromise
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("steered")
    await bridge.disposeAll()

    // Abort via AbortSignal while attempt 2 is in flight
    {
      const { ctx: ctx2 } = makeMockCtx()
      const { handles: handles2, createProc: createProc2 } = createFakeProcFactory()
      const bridge2 = new SessionBridgeManager(ctx2, "/tmp/acp-recovery-test", undefined, {
        createProc: createProc2,
        readPreamble: () => undefined,
      })

      const ac = new AbortController()
      const lm2 = bridge2.createLanguageModel("gemini-4-neon")
      const res2 = await lm2.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Abort on retry" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-404-retry-abort" },
        abortSignal: ac.signal,
      } as any)
      const readerPromise2 = readAllParts(res2.stream)

      await waitUntil(() => handles2[0]?.promptCalls.length === 1)
      const h2 = handles2[0]
      const sid2 = h2.promptCalls[0].sid

      h2.emitUpdate(sid2, {
        sessionUpdate: "agent_message_chunk",
        content: {
          type: "text",
          text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
        },
      })
      h2.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

      await waitUntil(() => h2.promptCalls.length === 2)
      expect(h2.promptCalls[1].blocks).toEqual([{ type: "text", text: "Continue." }])

      ac.abort()
      await waitUntil(() => h2.cancelCalls.length === 1)
      expect(h2.cancelCalls).toEqual([sid2])
      h2.promptCalls[1].settle.resolve({ stopReason: "cancelled" })

      const parts2 = await readerPromise2
      expect(parts2.some((p) => p.type === "error")).toBe(true)
      await bridge2.disposeAll()
    }
  })

  test("does not auto-retry on 404 if trajectory desync error was also seen in the same turn", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory({
      onPrompt(handle, _callIndex, sid, _blocks, settle) {
        queueMicrotask(() => {
          handle.emitUpdate(sid, {
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
            },
          })
          handle.emitUpdate(sid, {
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\n⚠ agent executor error: expected pending tool step at index 140, got status CORTEX_STEP_STATUS_RUNNING\n",
            },
          })
          settle.resolve({ stopReason: "end_turn" })
        })
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Both errors" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-404-plus-desync" },
    } as any)

    await readAllParts(res.stream)
    expect(handles[0].promptCalls).toHaveLength(1)
    expect((bridge as any).sessions.get("ses-404-plus-desync")?.pendingDesyncReset).toBe(true)
    await bridge.disposeAll()
  })
})

describe("self-healing next-turn reset on trajectory desync error", () => {
  test("agent executor error schedules softResetForHandoff, preserves diagnostic lastError, and starts fresh acpSessionId with text handoff on next turn", async () => {
    const { ctx } = makeMockCtx()
    let turnNumber = 0
    const { handles, createProc } = createFakeProcFactory({
      onPrompt(handle, _callIndex, sid, _blocks, settle) {
        turnNumber++
        queueMicrotask(() => {
          if (turnNumber === 1) {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: {
                type: "text",
                text: "Partial work before desync.\n⚠ agent executor error: expected pending tool step at index 140, got status CORTEX_STEP_STATUS_RUNNING\n",
              },
            })
            settle.resolve({ stopReason: "end_turn" })
          } else if (turnNumber === 2) {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Recovered cleanly on fresh trajectory!" },
            })
            settle.resolve({ stopReason: "end_turn" })
          } else {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Turn 3 normal continuation." },
            })
            settle.resolve({ stopReason: "end_turn" })
          }
        })
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const sessionID = "ses-desync-heal"

    // Turn 1: hits trajectory desync error
    const res1 = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Start task alpha" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID },
    } as any)
    const parts1 = await readAllParts(res1.stream)
    expect(parts1.find((p) => p.type === "finish")?.finishReason?.raw).toBe("end_turn")

    const stateAfterTurn1 = bridge.getState(sessionID)
    expect(stateAfterTurn1.cooldownUntil).toBeNull()
    expect(stateAfterTurn1.lastError).toContain("Trajectory desync")
    expect(stateAfterTurn1.lastError).toContain("concurrent writer")
    expect(stateAfterTurn1.acpSessionId).toBe("acp-sess-1")
    expect(handles).toHaveLength(1)
    expect(handles[0].promptCalls).toHaveLength(1)

    // Turn 2: purely ACP history (no foreign model turns), yet must self-heal via softResetForHandoff
    const res2 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Start task alpha" }] },
        {
          role: "assistant",
          providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
          content: [{ type: "text", text: "Partial work before desync." }],
        },
        { role: "user", content: [{ type: "text", text: "Please continue task alpha" }] },
      ],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID },
    } as any)
    const parts2 = await readAllParts(res2.stream)
    expect(collectText(parts2)).toBe("Recovered cleanly on fresh trajectory!")

    // Reused the same live proc (softResetForHandoff, not full respawn), closed old acpSessionId, created fresh acpSessionId
    expect(handles).toHaveLength(1)
    expect(handles[0].closeSessionCalls).toEqual(["acp-sess-1"])
    expect(handles[0].newSessionIds).toEqual(["acp-sess-1", "acp-sess-2"])
    expect(handles[0].promptCalls[1].sid).toBe("acp-sess-2")

    // Sent plain-text handoff blocks with historical context + latest user prompt
    const turn2PromptText = handles[0].promptCalls[1].blocks
      .filter((b): b is { type: "text"; text: string } => b.type === "text")
      .map((b) => b.text)
      .join("\n")
    expect(turn2PromptText).toContain(TEXT_ONLY_HANDOFF_HEADER)
    expect(turn2PromptText).toContain("[Historical user]: Start task alpha")
    expect(turn2PromptText).toContain("[Historical assistant]: Partial work before desync.")
    expect(turn2PromptText).toContain("Please continue task alpha")

    const stateAfterTurn2 = bridge.getState(sessionID)
    expect(stateAfterTurn2.acpSessionId).toBe("acp-sess-2")
    expect(stateAfterTurn2.lastError).toBeNull()

    // Turn 3: back to normal thin prompt on the healthy acp-sess-2 (no redundant reset)
    const res3 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Start task alpha" }] },
        {
          role: "assistant",
          providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
          content: [{ type: "text", text: "Recovered cleanly on fresh trajectory!" }],
        },
        { role: "user", content: [{ type: "text", text: "Now run step 3" }] },
      ],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID },
    } as any)
    const parts3 = await readAllParts(res3.stream)
    expect(collectText(parts3)).toBe("Turn 3 normal continuation.")
    expect(handles[0].newSessionIds).toEqual(["acp-sess-1", "acp-sess-2"])
    expect(handles[0].promptCalls[2].sid).toBe("acp-sess-2")
    expect(handles[0].promptCalls[2].blocks).toEqual([{ type: "text", text: "Now run step 3" }])

    await bridge.disposeAll()
  })

  test("also self-heals on non-pending variant 'expected tool step at index N'", async () => {
    const { ctx } = makeMockCtx()
    let call = 0
    const { handles, createProc } = createFakeProcFactory({
      onPrompt(handle, _callIndex, sid, _blocks, settle) {
        call++
        queueMicrotask(() => {
          if (call === 1) {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: {
                type: "text",
                text: "⚠ agent executor error: expected tool step at index 222, got CORTEX_STEP_TYPE_PLANNER_RESPONSE",
              },
            })
          } else {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Fresh session ok" },
            })
          }
          settle.resolve({ stopReason: "end_turn" })
        })
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const sessionID = "ses-desync-non-pending"

    const res1 = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "First" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID },
    } as any)
    await readAllParts(res1.stream)

    const res2 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "First" }] },
        {
          role: "assistant",
          providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
          content: [{ type: "text", text: "Error turn" }],
        },
        { role: "user", content: [{ type: "text", text: "Second" }] },
      ],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID },
    } as any)
    await readAllParts(res2.stream)

    expect(handles[0].closeSessionCalls).toEqual(["acp-sess-1"])
    expect(handles[0].newSessionIds).toEqual(["acp-sess-1", "acp-sess-2"])
    expect(handles[0].promptCalls[1].sid).toBe("acp-sess-2")
    await bridge.disposeAll()
  })
})

describe("streaming agent_message_chunk error false-positive protection", () => {
  test("extractUpstreamApiErrorChunk ignores prose, tables, inline quotes, and code-fence lines while catching real agy notices", () => {
    // Exact chunk from the incident where openui-lang output discussed (code 403) / PERMISSION_DENIED.
    expect(
      extractUpstreamApiErrorChunk(
        '"isGlobalBreakerError 仅匹配 (code 403) / PERMISSION_DENIED，且首块命中',
      ),
    ).toBeUndefined()

    // Bare token-boundary chunks mentioning error codes must never trip the breaker.
    expect(extractUpstreamApiErrorChunk("(code 403)")).toBeUndefined()
    expect(extractUpstreamApiErrorChunk("PERMISSION_DENIED")).toBeUndefined()
    expect(extractUpstreamApiErrorChunk("RESOURCE_EXHAUSTED (code 429)")).toBeUndefined()
    expect(extractUpstreamApiErrorChunk("Individual quota reached")).toBeUndefined()

    // Quoted, bulleted, blockquoted, or indented examples of agy warning lines are prose/code.
    expect(
      extractUpstreamApiErrorChunk('- ⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)'),
    ).toBeUndefined()
    expect(
      extractUpstreamApiErrorChunk('> ⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)'),
    ).toBeUndefined()
    expect(
      extractUpstreamApiErrorChunk('  ⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)'),
    ).toBeUndefined()
    expect(
      extractUpstreamApiErrorChunk(
        'expect(API_ERROR_ABORT_PATTERN.test("⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)")).toBe(true)',
      ),
    ).toBeUndefined()

    // Mid-line continuation without a leading newline must not trigger even if the token starts with the warning prefix.
    const midLineState = createStreamTextState()
    advanceStreamTextState(midLineState, "For example, agy logs ")
    expect(
      extractUpstreamApiErrorChunk(
        "API error (attempt 1): RESOURCE_EXHAUSTED (code 429)",
        midLineState,
      ),
    ).toBeUndefined()
    expect(
      extractUpstreamApiErrorChunk(
        "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)",
        midLineState,
      ),
    ).toBeUndefined()

    // Real agy mid-stream notice (with leading newline) right after unfinished prose STILL triggers.
    expect(
      extractUpstreamApiErrorChunk(
        "\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)\n",
        midLineState,
      ),
    ).toBe("⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)")

    // Inside an open fenced code block, streamed code lines starting with `⚠ ` do not trigger.
    const fenceState = createStreamTextState()
    advanceStreamTextState(fenceState, "```text\n")
    expect(fenceState.inCodeFence).toBe(true)
    expect(
      extractUpstreamApiErrorChunk(
        "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)\n",
        fenceState,
      ),
    ).toBeUndefined()
    // But a genuine agy `\n⚠ ...` injection (starting with a newline and containing no closing fence) still triggers.
    expect(
      extractUpstreamApiErrorChunk(
        "\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)\n",
        fenceState,
      ),
    ).toBe("⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)")
    // Whereas a chunk with a closing code fence is model output, not an agy injection.
    expect(
      extractUpstreamApiErrorChunk(
        "\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)\n```\n",
        fenceState,
      ),
    ).toBeUndefined()

    // Real standalone agy notices at block start still trigger.
    expect(
      extractUpstreamApiErrorChunk("⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)"),
    ).toBe("⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)")
    expect(
      extractUpstreamApiErrorChunk("API error (attempt 1): RESOURCE_EXHAUSTED (code 429)"),
    ).toBe("API error (attempt 1): RESOURCE_EXHAUSTED (code 429)")
    expect(
      extractUpstreamApiErrorChunk("\n⚠ PERMISSION_DENIED (code 403): Account suspended\n"),
    ).toBe("⚠ PERMISSION_DENIED (code 403): Account suspended")

    // 404 and trajectory desync chunk detectors also ignore prose references.
    expect(
      isTransientNotFound404Chunk("We handle NOT_FOUND (code 404): Requested entity was not found in recovery."),
    ).toBe(false)
    expect(
      isTransientNotFound404Chunk("\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n"),
    ).toBe(true)
    expect(
      extractTrajectoryDesyncChunk("The regex matches agent executor error: expected pending tool step at index 140."),
    ).toBeUndefined()
    expect(
      extractTrajectoryDesyncChunk(
        "\n⚠ agent executor error: expected pending tool step at index 140, got status CORTEX_STEP_STATUS_RUNNING\n",
      ),
    ).toContain("agent executor error: expected pending tool step at index 140")

    // isSyntheticRestartAfterError does not falsely suppress restart resume when the previous assistant turn only discussed 403/PERMISSION_DENIED.
    expect(
      isSyntheticRestartAfterError([
        {
          role: "assistant",
          content: [
            {
              type: "text",
              text: 'isGlobalBreakerError currently checks `(code 403)` and `PERMISSION_DENIED`.',
            },
          ],
        },
        {
          role: "user",
          content: [{ type: "text", text: "The server restarted while you were working. Continue." }],
        },
      ] as any),
    ).toBe(false)
    expect(
      isSyntheticRestartAfterError([
        {
          role: "assistant",
          content: [
            {
              type: "text",
              text: "Partial work\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)\n",
            },
          ],
        },
        {
          role: "user",
          content: [{ type: "text", text: "The server restarted while you were working. Continue." }],
        },
      ] as any),
    ).toBe(true)
  })

  test("primary doStream does not halt, trip breaker, retry 404, or schedule desync reset when model prose/openui-lang discusses error strings", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory({
      onPrompt(handle, _callIndex, sid, _blocks, settle) {
        queueMicrotask(() => {
          const chunks = [
            "```openui-lang\n",
            'root = Stack([table])\n',
            'table = Table(["P", "Detail"], [\n',
            '  ["P2", ',
            '"isGlobalBreakerError 仅匹配 (code 403) / PERMISSION_DENIED，且首块命中"],\n',
            '  ["P3", "Also covers ',
            '(code 429) and RESOURCE_EXHAUSTED and Individual quota reached"]\n',
            "])\n",
            "```\n\n",
            "```text\n",
            "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)\n",
            "```\n",
            "Note: NOT_FOUND (code 404): Requested entity was not found and agent executor error: expected pending tool step at index 140 are also handled.",
          ]
          for (const chunk of chunks) {
            handle.emitUpdate(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: chunk },
            })
          }
          settle.resolve({ stopReason: "end_turn" })
        })
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const sessionID = "ses-prose-error-codes"
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Summarize agy changes" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID },
    } as any)

    const parts = await readAllParts(res.stream)
    const fullText = collectText(parts)
    expect(fullText).toContain("isGlobalBreakerError 仅匹配 (code 403) / PERMISSION_DENIED")
    expect(fullText).toContain("```\n\n```text\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)\n```")
    expect(fullText).not.toContain("Antigravity ACP halted")
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("end_turn")
    expect(handles[0].promptCalls).toHaveLength(1)
    expect(handles[0].proc.isClosed).toBe(false)
    expect(bridge.isCircuitOpenForModel("gemini-4-neon")).toBe(false)
    expect((bridge as any).sessions.get(sessionID)?.pendingDesyncReset).toBeFalsy()
    await bridge.disposeAll()
  })

  test("primary doStream still halts and trips global breaker on real mid-stream 403 warning notice", async () => {
    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory({ autoSettleOnCancel: true })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Start work" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-real-midstream-403" },
    } as any)

    const readerPromise = readAllParts(res.stream)
    await waitUntil(() => handles[0]?.promptCalls.length === 1)
    const h = handles[0]
    const sid = h.promptCalls[0].sid

    h.emitUpdate(sid, {
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Working on your request..." },
    })
    h.emitUpdate(sid, {
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "\n⚠ PERMISSION_DENIED (code 403): Account suspended\n" },
    })

    const parts = await readerPromise
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("api_error_halted")
    expect(collectText(parts)).toContain("Antigravity ACP halted immediately after 1st upstream error")
    expect(bridge.isCircuitOpenForModel("gemini-4-neon")).toBe(true)
    expect(h.proc.isClosed).toBe(true)
    await bridge.disposeAll()
  })

  test("primary doGenerate does not falsely halt when output mentions (code 403) or PERMISSION_DENIED", async () => {
    const { ctx } = makeMockCtx()
    const { createProc } = createFakeProcFactory({
      onPrompt(handle, _callIndex, sid, _blocks, settle) {
        queueMicrotask(() => {
          handle.emitUpdate(sid, {
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "Fix (code 403) / PERMISSION_DENIED false positive",
            },
          })
          settle.resolve({ stopReason: "end_turn" })
        })
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const out = await lm.doGenerate({
      prompt: [{ role: "user", content: [{ type: "text", text: "Generate title" }] }],
      headers: { "x-opencode-session-id": "ses-gen-title", "x-opencode-request-kind": "primary" },
    } as any)

    expect(out.content).toEqual([
      { type: "text", text: "Fix (code 403) / PERMISSION_DENIED false positive" },
    ])
    expect(bridge.isCircuitOpenForModel("gemini-4-neon")).toBe(false)
    await bridge.disposeAll()
  })

  test("5-hour rolling usage limit errors trip single-pool cooldown, block outer retry, and do not false-trigger on prose", async () => {
    expect(API_ERROR_ABORT_PATTERN.test("5-hour usage limit reached")).toBe(true)
    expect(API_ERROR_ABORT_PATTERN.test("Usage limit reached. Select another model.")).toBe(true)
    expect(isNonRetryableAcpError(new Error("5-hour usage limit reached"))).toBe(true)
    expect(isNonRetryableAcpError({ data: { message: "Usage limit reached" } })).toBe(true)
    expect(
      extractUpstreamApiErrorChunk("\n⚠ 5-hour usage limit reached. Select another model.\n"),
    ).toBe("⚠ 5-hour usage limit reached. Select another model.")
    // Normal prose discussing the new 1.5.25 message must NOT trip the stream abort.
    expect(
      extractUpstreamApiErrorChunk('1.5.25 returns "5-hour usage limit reached" instead of retrying.'),
    ).toBeUndefined()

    const { ctx } = makeMockCtx()
    const { handles, createProc } = createFakeProcFactory({ autoSettleOnCancel: true })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-recovery-test", undefined, {
      createProc,
      readPreamble: () => undefined,
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Run task" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-5h-limit" },
    } as any)

    const readerPromise = readAllParts(res.stream)
    await waitUntil(() => handles[0]?.promptCalls.length === 1)
    handles[0].promptCalls[0].settle.reject(new Error("5-hour usage limit reached"))

    const parts = await readerPromise
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("quota_cooldown")
    expect(collectText(parts)).toContain("5-hour usage limit reached")
    // Trips only the current model pool (gemini), preserving the live proc and leaving claude unaffected.
    expect(bridge.isCircuitOpenForModel("gemini-4-neon")).toBe(true)
    expect(bridge.isCircuitOpenForModel("claude-sonnet-4-6")).toBe(false)
    expect(handles[0].proc.isClosed).toBe(false)
    await bridge.disposeAll()
  })
})
