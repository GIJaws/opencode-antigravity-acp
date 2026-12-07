import { describe, expect, test } from "bun:test"
import { Effect, Queue, Scope, Stream } from "effect"
import {
  AcpProcess,
  type AcpElicitationRequestParams,
  type AcpPermissionRequestParams,
  type AcpProcessOptions,
  type AcpPromptResult,
  type AcpSessionUpdate,
} from "../src/acp-client.js"
import { resolvePluginConfig } from "../src/config.js"
import {
  ACP_PROVIDER_ID,
  hasTrailingUserMessageAfterToolResults,
} from "../src/history-sanitizer.js"
import pluginDef from "../src/index.js"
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

function makeMockCtx(extra: {
  readonly options?: Record<string, unknown>
  readonly permissionAssert?: (input: any) => Effect.Effect<void, unknown>
} = {}) {
  const store = new Map<string, any>()
  const eventSubscribers: Array<{
    readonly types: readonly string[]
    readonly emit: (evt: any) => void
  }> = []

  const ctx: any = {
    location: { directory: "/tmp/acp-steer-test" },
    options: extra.options ?? {},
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
      get: () => Effect.succeed({ location: { directory: "/tmp/acp-steer-test" } }),
      update: () => Effect.void,
      synthetic: () => Effect.succeed({}),
      hook: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    permission: {
      assert: extra.permissionAssert ?? (() => Effect.void),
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
      subscribe: (filter: { readonly types: readonly string[] }) => {
        const q = Effect.runSync(Queue.unbounded<any>())
        eventSubscribers.push({
          types: filter.types,
          emit: (evt) => {
            if (filter.types.includes(evt?.type)) {
              Effect.runSync(Queue.offer(q, evt))
            }
          },
        })
        return Stream.fromQueue(q)
      },
    },
    mcp: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    command: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
  }

  return {
    ctx,
    store,
    eventSubscribers,
    emitEvent(evt: any) {
      for (const sub of eventSubscribers) {
        sub.emit(evt)
      }
    },
  }
}

interface FakeProcHandle {
  readonly proc: any
  readonly opts: AcpProcessOptions
  readonly promptCalls: Array<{
    readonly sid: string
    readonly blocks: any[]
    readonly settle: ReturnType<typeof deferred<AcpPromptResult>>
  }>
  readonly cancelCalls: string[]
  readonly newSessionCalls: any[]
  readonly emitUpdate: (update: AcpSessionUpdate) => void
  readonly requestPermission: (params: AcpPermissionRequestParams) => Promise<any>
  readonly requestElicitation: (params: AcpElicitationRequestParams) => Promise<any>
}

function createFakeProcFactory(options: {
  readonly autoSettleOnCancel?: boolean
  readonly onCancel?: (handle: FakeProcHandle, sid: string) => void
  readonly onPromptStart?: (handle: FakeProcHandle, callIndex: number, sid: string, blocks: any[]) => void
} = {}) {
  const handles: FakeProcHandle[] = []
  let seq = 0

  const createProc = (opts: AcpProcessOptions) => {
    const promptCalls: FakeProcHandle["promptCalls"] = []
    const cancelCalls: string[] = []
    const newSessionCalls: any[] = []

    const proc: any = {
      isClosed: false,
      disposed: false,
      agentCapabilities: undefined,
      initialize: async () => {
        const res = {
          protocolVersion: 1,
          agentCapabilities: { loadSession: true },
        }
        proc.agentCapabilities = res.agentCapabilities
        return res
      },
      authenticate: async () => ({}),
      newSession: async (params: any) => {
        newSessionCalls.push(params)
        return { sessionId: `acp-steer-sess-${++seq}` }
      },
      resumeSession: async (params: any) => ({ sessionId: params.sessionId }),
      setModel: async () => {},
      setConfigOption: async () => {},
      setMode: async () => {},
      prompt: (sid: string, blocks: any[]) => {
        const settle = deferred<AcpPromptResult>()
        const idx = promptCalls.length
        promptCalls.push({ sid, blocks, settle })
        options.onPromptStart?.(handle, idx, sid, blocks)
        return settle.promise
      },
      cancel: async (sid: string) => {
        cancelCalls.push(sid)
        options.onCancel?.(handle, sid)
        if (options.autoSettleOnCancel !== false) {
          const last = promptCalls.at(-1)
          last?.settle.resolve({ stopReason: "cancelled" })
        }
        return true
      },
      notifyCancel: (sid: string) => {
        cancelCalls.push(sid)
      },
      closeSession: async () => {},
      dispose: async () => {
        proc.disposed = true
        proc.isClosed = true
      },
    }

    const handle: FakeProcHandle = {
      proc,
      opts,
      promptCalls,
      cancelCalls,
      newSessionCalls,
      emitUpdate: (update) => {
        const sid = promptCalls.at(-1)?.sid ?? `acp-steer-sess-${seq}`
        opts.onUpdate?.(sid, update)
      },
      requestPermission: (params) => opts.onPermissionRequest!(params),
      requestElicitation: (params) => opts.onElicitation!(params),
    }

    handles.push(handle)
    return proc as AcpProcess
  }

  return { createProc, handles }
}

describe("Steer config & capability capture", () => {
  test("resolvePluginConfig enables steer by default and honors options.steer & ANTIGRAVITY_ACP_STEER", () => {
    expect(resolvePluginConfig(undefined, {}).steerEnabled).toBe(true)
    expect(resolvePluginConfig({ steer: false }, {}).steerEnabled).toBe(false)
    expect(resolvePluginConfig({ steer: true }, {}).steerEnabled).toBe(true)
    expect(resolvePluginConfig({ steer: true }, { ANTIGRAVITY_ACP_STEER: "off" }).steerEnabled).toBe(
      false,
    )
    expect(resolvePluginConfig({ steer: false }, { ANTIGRAVITY_ACP_STEER: "1" }).steerEnabled).toBe(
      true,
    )
  })

  test("AcpProcess.initialize() captures and exposes agentCapabilities", async () => {
    const proc = Object.create(AcpProcess.prototype) as AcpProcess
    expect(proc.agentCapabilities).toBeUndefined()
    ;(proc as any).request = async (method: string) => {
      expect(method).toBe("initialize")
      return {
        protocolVersion: 1,
        agentCapabilities: {
          loadSession: true,
          promptCapabilities: { image: true },
          _meta: { steering: { supported: true } },
        },
      }
    }
    const res = await proc.initialize()
    expect(res.protocolVersion).toBe(1)
    expect(proc.agentCapabilities).toEqual({
      loadSession: true,
      promptCapabilities: { image: true },
      _meta: { steering: { supported: true } },
    })
  })

  test("hasTrailingUserMessageAfterToolResults distinguishes plain tool continuation from trailing user steer", () => {
    const callIds = new Set(["oc_relay_1"])
    expect(
      hasTrailingUserMessageAfterToolResults(
        [
          { role: "user", content: [{ type: "text", text: "Initial ask" }] },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "oc_relay_1",
                toolName: "execute",
                output: { type: "text", value: "ok" },
              },
            ],
          },
        ] as any,
        callIds,
      ),
    ).toBe(false)

    expect(
      hasTrailingUserMessageAfterToolResults(
        [
          { role: "user", content: [{ type: "text", text: "Initial ask" }] },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "oc_relay_1",
                toolName: "execute",
                output: { type: "text", value: "ok" },
              },
            ],
          },
          { role: "user", content: [{ type: "text", text: "Change direction now" }] },
        ] as any,
        callIds,
      ),
    ).toBe(true)

    expect(
      hasTrailingUserMessageAfterToolResults(
        [
          { role: "user", content: [{ type: "text", text: "Initial ask" }] },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "oc_relay_1",
                toolName: "execute",
                output: { type: "text", value: "ok" },
              },
            ],
          },
          { role: "user", content: [{ type: "text", text: "   \n  " }] },
        ] as any,
        callIds,
      ),
    ).toBe(false)
  })
})

describe("SessionBridgeManager.handleSteer", () => {
  test("immediate steer when idle-thinking cancels cleanly, closes stream with stop/steered (no error), and continues on same live acpSessionId", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory({ autoSettleOnCancel: false })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const lm = bridge.createLanguageModel("gemini-3-flash")
    const sid = "sess-steer-idle"

    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Think about life" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]
    const acpSid = handle.promptCalls[0].sid

    // Stream open thought + partial text while no tools are running
    handle.emitUpdate({
      sessionUpdate: "agent_thought_chunk",
      content: { type: "text", text: "Thinking..." },
    })
    handle.emitUpdate({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Partial reply" },
    })

    // Trigger steer immediately while idle-thinking
    await bridge.handleSteer(sid)
    // Second call after already steered is an idempotent no-op
    await bridge.handleSteer(sid)

    const parts1 = await parts1Promise
    expect(handle.cancelCalls).toEqual([acpSid])
    expect(handle.proc.disposed).toBe(false)
    expect(parts1.some((p) => p.type === "error")).toBe(false)
    expect(parts1.some((p) => p.type === "reasoning-end")).toBe(true)
    expect(parts1.some((p) => p.type === "text-end")).toBe(true)
    const finishPart = parts1.find((p) => p.type === "finish")
    expect(finishPart?.finishReason).toEqual({ unified: "stop", raw: "steered" })
    expect(bridge.getState(sid).busy).toBe(false)

    // Turn 2 starts BEFORE Turn 1's cancelled session/prompt settles on agy:
    // it must wait on s.settlingPrompt and reuse the EXACT same live acpSessionId.
    const turn2Promise = lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Think about life" }] },
        {
          role: "assistant",
          content: [
            {
              type: "text",
              text: "Partial reply",
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
            },
          ],
        },
        { role: "user", content: [{ type: "text", text: "Actually answer in one word" }] },
      ],
    } as any)

    // Give turn2 a tick to hit the settlingPrompt barrier; it must not send prompt #2 yet
    await new Promise((r) => setTimeout(r, 20))
    expect(handle.promptCalls.length).toBe(1)

    // Now agy settles Turn 1 as cancelled
    handle.promptCalls[0].settle.resolve({ stopReason: "cancelled" })

    const turn2 = await turn2Promise
    const parts2Promise = readAllParts(turn2.stream)
    await waitUntil(() => handle.promptCalls.length === 2)

    expect(handles.length).toBe(1)
    expect(handle.newSessionCalls.length).toBe(1)
    expect(handle.promptCalls[1].sid).toBe(acpSid)
    expect(handle.promptCalls[1].blocks).toEqual([
      { type: "text", text: "Actually answer in one word" },
    ])

    handle.emitUpdate({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "42" },
    })
    handle.promptCalls[1].settle.resolve({ stopReason: "end_turn" })
    const parts2 = await parts2Promise
    expect(parts2.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    })
    await bridge.disposeAll()
  })

  test("deferred steer waits for all in-flight native tools to complete before cancelling and preserves same acpSessionId", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const lm = bridge.createLanguageModel("gemini-3-flash")
    const sid = "sess-steer-deferred"

    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Read package.json and tsconfig.json" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]
    const acpSid = handle.promptCalls[0].sid

    // Two native tools start in flight
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "native-1",
      name: "read_file",
      kind: "read",
      status: "in_progress",
      rawInput: { Path: "package.json" },
    })
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "native-2",
      name: "read_file",
      kind: "read",
      status: "in_progress",
      rawInput: { Path: "tsconfig.json" },
    })

    // First steer arrives while tools are running: must arm pendingSteerCancel and NOT cancel yet
    await bridge.handleSteer(sid)
    expect(handle.cancelCalls).toEqual([])
    expect(bridge.getState(sid).busy).toBe(true)

    // First tool completes: second tool still open, so still NO cancel
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "native-1",
      status: "completed",
      content: [{ type: "content", content: { type: "text", text: "{\"name\":\"pkg\"}" } }],
    })
    await new Promise((r) => setTimeout(r, 15))
    expect(handle.cancelCalls).toEqual([])

    // Second tool completes: now both sets are empty -> deferred steer-cancel fires immediately!
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "native-2",
      status: "completed",
      content: [{ type: "content", content: { type: "text", text: "{\"compilerOptions\":{}}" } }],
    })

    const parts1 = await parts1Promise
    expect(handle.cancelCalls).toEqual([acpSid])
    expect(handle.proc.disposed).toBe(false)

    // Both completed tool results were emitted BEFORE finish(stop/steered)
    const toolResults = parts1.filter((p) => p.type === "tool-result")
    expect(toolResults.map((r) => r.toolCallId)).toEqual(["native-1", "native-2"])
    expect(toolResults.every((r) => r.isError === false)).toBe(true)
    const finishPart = parts1.find((p) => p.type === "finish")
    expect(finishPart?.finishReason).toEqual({ unified: "stop", raw: "steered" })
    expect(parts1.some((p) => p.type === "error")).toBe(false)

    // Next turn continues on the same live acpSessionId
    const turn2 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Read package.json and tsconfig.json" }] },
        {
          role: "assistant",
          content: [
            {
              type: "text",
              text: "read files",
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
            },
          ],
        },
        { role: "user", content: [{ type: "text", text: "Just tell me the name" }] },
      ],
    } as any)
    const parts2Promise = readAllParts(turn2.stream)
    await waitUntil(() => handle.promptCalls.length === 2)
    expect(handle.promptCalls[1].sid).toBe(acpSid)
    handle.promptCalls[1].settle.resolve({ stopReason: "end_turn" })
    await parts2Promise
    await bridge.disposeAll()
  })

  test("second steer while pendingSteerCancel is armed immediately cancels stuck command and unblocks pending permission waiters", async () => {
    const permissionNeverResolves = deferred<void>()
    const { ctx } = makeMockCtx({
      permissionAssert: () => Effect.promise(() => permissionNeverResolves.promise),
    })
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig({ defaultMode: "default" }, {}),
    })
    const lm = bridge.createLanguageModel("gemini-3-flash")
    const sid = "sess-steer-hatch"
    bridge.updateContextSnapshot(sid, { systemText: "", agent: "build", tools: {} })

    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Run long command" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]
    const acpSid = handle.promptCalls[0].sid

    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "stuck-cmd-1",
      name: "run_command",
      kind: "execute",
      status: "in_progress",
      rawInput: { CommandLine: "sleep 999" },
    })

    // Also start an open permission request that would otherwise block forever
    const permPromise = handle.requestPermission({
      sessionId: acpSid,
      toolCall: { toolCallId: "stuck-cmd-1", name: "run_command", kind: "execute", title: "sleep 999" },
      options: [
        { optionId: "allow_once", kind: "allow_once" },
        { optionId: "reject_once", kind: "reject_once" },
      ],
    })

    // First steer arms pendingSteerCancel (does not cancel yet)
    await bridge.handleSteer(sid)
    expect(handle.cancelCalls).toEqual([])

    // Second steer triggers immediate safety hatch cancel!
    await bridge.handleSteer(sid)

    const [parts1, permOutcome] = await Promise.all([parts1Promise, permPromise])
    expect(permOutcome).toEqual({ outcome: "cancelled" })
    expect(handle.cancelCalls).toEqual([acpSid])
    expect(handle.proc.disposed).toBe(false)
    expect(parts1.some((p) => p.type === "error")).toBe(false)

    const cancelledToolResult = parts1.find(
      (p) => p.type === "tool-result" && p.toolCallId === "stuck-cmd-1",
    )
    expect(cancelledToolResult?.isError).toBe(true)
    expect(cancelledToolResult?.result?.status).toBe("cancelled")
    expect(parts1.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "steered",
    })
    await bridge.disposeAll()
  })

  test("config toggle steer: false makes handleSteer a no-op", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig({ steer: false }, {}),
    })
    expect(bridge.isSteerEnabled()).toBe(false)

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const sid = "sess-steer-disabled"
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Hello" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]

    await bridge.handleSteer(sid)
    expect(handle.cancelCalls).toEqual([])
    expect(bridge.getState(sid).busy).toBe(true)

    handle.emitUpdate({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Still running" },
    })
    handle.promptCalls[0].settle.resolve({ stopReason: "end_turn" })
    const parts1 = await parts1Promise
    expect(parts1.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    })
    await bridge.disposeAll()
  })

  test("first steer while only passive background wait tool (acp_schedule / acp_swarm_wait) is open immediately cancels and emits cancelled tool-result", async () => {
    for (const [nativeName, expectedToolName] of [
      ["schedule", "acp_schedule"],
      ["swarm_wait", "acp_swarm_wait"],
    ] as const) {
      const { ctx } = makeMockCtx()
      const { createProc, handles } = createFakeProcFactory()
      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
        createProc,
        pluginConfig: resolvePluginConfig(undefined, {}),
      })
      const lm = bridge.createLanguageModel("gemini-3-flash")
      const sid = `sess-steer-passive-${nativeName}`

      const turn1 = await lm.doStream({
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
        prompt: [{ role: "user", content: [{ type: "text", text: "Wait in background" }] }],
      } as any)
      const parts1Promise = readAllParts(turn1.stream)

      await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
      const handle = handles[0]
      const acpSid = handle.promptCalls[0].sid

      handle.emitUpdate({
        sessionUpdate: "tool_call",
        toolCallId: `passive-${nativeName}-1`,
        name: nativeName,
        status: "in_progress",
        rawInput:
          nativeName === "schedule"
            ? { DurationSeconds: 900, Prompt: "wake up" }
            : { since: 10 },
      })

      // Single (first) steer must immediately trigger executeSteerCancel — NOT defer!
      await bridge.handleSteer(sid)

      const parts1 = await parts1Promise
      expect(handle.cancelCalls).toEqual([acpSid])
      expect(handle.proc.disposed).toBe(false)
      expect(parts1.some((p) => p.type === "error")).toBe(false)

      const cancelledResult = parts1.find(
        (p) => p.type === "tool-result" && p.toolCallId === `passive-${nativeName}-1`,
      )
      expect(cancelledResult).toBeDefined()
      expect(cancelledResult?.toolName).toBe(expectedToolName)
      expect(cancelledResult?.isError).toBe(true)
      expect(cancelledResult?.result?.status).toBe("cancelled")
      expect(parts1.find((p) => p.type === "finish")?.finishReason).toEqual({
        unified: "stop",
        raw: "steered",
      })
      expect(bridge.getState(sid).busy).toBe(false)
      await bridge.disposeAll()
    }
  })

  test("first steer while both acp_schedule and foreground bash are open defers until bash finishes, then cancels immediately with acp_schedule still open", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const lm = bridge.createLanguageModel("gemini-3-flash")
    const sid = "sess-steer-schedule-plus-bash"

    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Schedule and run command" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]
    const acpSid = handle.promptCalls[0].sid

    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "sched-bg-1",
      name: "schedule",
      status: "in_progress",
      rawInput: { DurationSeconds: 900, Prompt: "check later" },
    })
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "bash-fg-1",
      name: "run_command",
      kind: "execute",
      status: "in_progress",
      rawInput: { CommandLine: "echo hi" },
    })

    // First steer arrives while bash is running alongside acp_schedule: must defer for bash
    await bridge.handleSteer(sid)
    await new Promise((r) => setTimeout(r, 15))
    expect(handle.cancelCalls).toEqual([])
    expect(bridge.getState(sid).busy).toBe(true)

    // Foreground bash completes while acp_schedule remains open -> deferred steer fires immediately!
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "bash-fg-1",
      status: "completed",
      content: [{ type: "content", content: { type: "text", text: "hi" } }],
    })

    const parts1 = await parts1Promise
    expect(handle.cancelCalls).toEqual([acpSid])
    expect(handle.proc.disposed).toBe(false)
    expect(parts1.some((p) => p.type === "error")).toBe(false)

    const bashResult = parts1.find((p) => p.type === "tool-result" && p.toolCallId === "bash-fg-1")
    expect(bashResult?.toolName).toBe("bash")
    expect(bashResult?.isError).toBe(false)

    const schedResult = parts1.find(
      (p) => p.type === "tool-result" && p.toolCallId === "sched-bg-1",
    )
    expect(schedResult?.toolName).toBe("acp_schedule")
    expect(schedResult?.isError).toBe(true)
    expect(schedResult?.result?.status).toBe("cancelled")

    expect(parts1.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "steered",
    })
    await bridge.disposeAll()
  })

  test("relayed mcp_oc_* tool call flushes cleanly via tryFlushToolCalls while acp_schedule is open in the background", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const sid = "sess-flush-with-schedule"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: {
        execute: {
          description: "Run JS code",
          input: { type: "object", properties: { code: { type: "string" } } },
        },
      },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Schedule then run execute" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]

    // Background acp_schedule stays open (in_progress)
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "sched-bg-flush",
      name: "schedule",
      status: "in_progress",
      rawInput: { DurationSeconds: 900, Prompt: "timer" },
    })

    // agy invokes relayed mcp_oc_execute while acp_schedule is still open
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "acp-mcp-while-sched",
      name: "mcp_oc_execute",
      status: "in_progress",
    })
    const mcpCallPromise = (bridge as any).handleIncomingMcpCall(
      sid,
      "execute",
      { code: "return 42" },
      new AbortController().signal,
    )

    // tryFlushToolCalls must NOT be blocked by acp_schedule: turn1 closes promptly with tool-calls
    const parts1 = await parts1Promise
    expect(parts1.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "tool-calls",
      raw: "tool_calls",
    })
    const schedCallIndex = parts1.findIndex(
      (p) => p.type === "tool-call" && p.toolCallId === "sched-bg-flush",
    )
    const schedResultIndex = parts1.findIndex(
      (p) => p.type === "tool-result" && p.toolCallId === "sched-bg-flush",
    )
    const finish1Index = parts1.findIndex((p) => p.type === "finish")
    expect(schedCallIndex).toBeGreaterThanOrEqual(0)
    expect(schedResultIndex).toBeGreaterThan(schedCallIndex)
    expect(schedResultIndex).toBeLessThan(finish1Index)
    expect(parts1[schedResultIndex]).toMatchObject({
      type: "tool-result",
      toolCallId: "sched-bg-flush",
      toolName: "acp_schedule",
      isError: false,
      result: { status: "running_in_background" },
    })
    const toolCallPart = parts1.find((p) => p.type === "tool-call" && p.toolName === "execute")
    expect(toolCallPart).toBeDefined()

    // Continuation delivers the tool result and resolves cleanly on the same prompt
    const turn2 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Schedule then run execute" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: toolCallPart.toolCallId,
              toolName: "execute",
              output: { type: "text", value: "42" },
            },
          ],
        },
      ],
    } as any)
    const parts2Promise = readAllParts(turn2.stream)

    expect(await mcpCallPromise).toEqual({
      content: [{ type: "text", text: "42" }],
      isError: false,
    })
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "acp-mcp-while-sched",
      status: "completed",
    })
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "sched-bg-flush",
      status: "completed",
      content: [{ type: "content", content: { type: "text", text: "timer fired" } }],
    })
    handle.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

    const parts2 = await parts2Promise
    expect(parts2.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    })
    // OpenCode throws "Tool result before call" if a continuation step emits a
    // tool-result for a toolCallId whose tool-call was emitted in an earlier step.
    expect(parts2.filter((p) => p.type === "tool-result")).toEqual([])
    await bridge.disposeAll()
  })

  test("steer during continuation step after acp_schedule crossed tryFlushToolCalls emits no orphan cancelled tool-result", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const sid = "sess-steer-after-schedule-flush"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: {
        execute: {
          description: "Run JS code",
          input: { type: "object", properties: { code: { type: "string" } } },
        },
      },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Schedule and report" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]

    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "sched-steer-cross-step",
      name: "schedule",
      status: "in_progress",
      rawInput: { DurationSeconds: 90, Prompt: "check CI" },
    })
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "acp-mcp-report",
      name: "mcp_oc_execute",
      status: "in_progress",
    })
    const mcpCallPromise = (bridge as any).handleIncomingMcpCall(
      sid,
      "execute",
      { code: "return 'ok'" },
      new AbortController().signal,
    )

    const parts1 = await parts1Promise
    const toolCallPart = parts1.find((p) => p.type === "tool-call" && p.toolName === "execute")
    expect(toolCallPart).toBeDefined()
    expect(
      parts1.find((p) => p.type === "tool-result" && p.toolCallId === "sched-steer-cross-step"),
    ).toMatchObject({
      isError: false,
      result: { status: "running_in_background" },
    })

    const turn2 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Schedule and report" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: toolCallPart.toolCallId,
              toolName: "execute",
              output: { type: "text", value: "ok" },
            },
          ],
        },
      ],
    } as any)
    const parts2Promise = readAllParts(turn2.stream)

    expect(await mcpCallPromise).toEqual({
      content: [{ type: "text", text: "ok" }],
      isError: false,
    })
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "acp-mcp-report",
      status: "completed",
    })

    // User steers while agy is still sleeping on the 90s schedule timer in step 2.
    await bridge.handleSteer(sid)
    await waitUntil(() => handle.cancelCalls.length === 1)
    handle.promptCalls[0].settle.resolve({ stopReason: "cancelled" })

    const parts2 = await parts2Promise
    expect(parts2.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "steered",
    })
    // Must not emit an orphan cancelled tool-result for Step 1's sched-steer-cross-step
    expect(parts2.filter((p) => p.type === "tool-result")).toEqual([])
    await bridge.disposeAll()
  })

  test("bypassNativeTools question flush drops open native tool from Step 2 updates without fabricating Step 1 result", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const sid = "sess-bypass-question-cross-step"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: {
        question: {
          description: "Ask the user",
          input: { type: "object", properties: { questions: { type: "array" } } },
        },
      },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Run command and ask" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]

    // Unrelated blocking native tool is open when ask_question elicitation arrives first.
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "bg-bash-bypass",
      name: "run_command",
      status: "in_progress",
      rawInput: { CommandLine: "echo hi" },
    })

    const elicitationPromise = handle.requestElicitation({
      mode: "form",
      message: "Proceed?",
      requestedSchema: {
        type: "object",
        properties: {
          q0: {
            type: "string",
            title: "Proceed?",
            oneOf: [
              { const: "yes", title: "Yes" },
              { const: "no", title: "No" },
            ],
          },
        },
        required: ["q0"],
      },
    })

    const parts1 = await parts1Promise
    const questionCall = parts1.find((p) => p.type === "tool-call" && p.toolName === "question")
    expect(questionCall).toBeDefined()
    // Must NOT fabricate a result for the unrelated blocking native tool in Step 1.
    expect(
      parts1.find((p) => p.type === "tool-result" && p.toolCallId === "bg-bash-bypass"),
    ).toBeUndefined()

    const turn2 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Run command and ask" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: questionCall.toolCallId,
              toolName: "question",
              output: {
                type: "text",
                value:
                  'User has answered your questions: "Proceed?"="Yes". You can now continue with the user\'s answers in mind.',
              },
            },
          ],
        },
      ],
    } as any)
    const parts2Promise = readAllParts(turn2.stream)

    expect(await elicitationPromise).toEqual({ action: "accept", content: { q0: "yes" } })
    // Late terminal update for Step 1's unrelated tool arrives in Step 2: must be ignored.
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "bg-bash-bypass",
      status: "completed",
      content: [{ type: "content", content: { type: "text", text: "hi" } }],
    })
    handle.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

    const parts2 = await parts2Promise
    expect(parts2.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    })
    expect(parts2.filter((p) => p.type === "tool-result")).toEqual([])
    await bridge.disposeAll()
  })
})

describe("Code Mode & ask_question trailing steer fix", () => {
  test("Code Mode trailing user steer resolves MCP with unmodified tool output, waits for tool_call_update(completed), cancels, and sends steer on same live acpSessionId", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const sid = "sess-codemode-steer"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: {
        execute: {
          description: "Run JS code",
          input: { type: "object", properties: { code: { type: "string" } } },
        },
      },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Call execute to fetch secret" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]
    const acpSid = handle.promptCalls[0].sid

    // agy announces mcp_oc_execute and calls the HTTP MCP relay
    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "acp-mcp-1",
      name: "mcp_oc_execute",
      status: "in_progress",
    })
    const mcpCallPromise = (bridge as any).handleIncomingMcpCall(
      sid,
      "execute",
      { code: "return secret()" },
      new AbortController().signal,
    )

    // Turn 1 closes cleanly with finishReason: "tool-calls"
    const parts1 = await parts1Promise
    expect(parts1.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "tool-calls",
      raw: "tool_calls",
    })
    const toolCallPart = parts1.find((p) => p.type === "tool-call")
    expect(toolCallPart).toBeDefined()

    // OpenCode executes the tool and delivers BOTH the tool-result AND a trailing user steer message!
    const exactSecret = '{"token":"SECRET_TOKEN_94821"}'
    const turn2Promise = lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Call execute to fetch secret" }] },
        {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              toolCallId: toolCallPart.toolCallId,
              toolName: "execute",
              input: { code: "return secret()" },
            },
          ],
        },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: toolCallPart.toolCallId,
              toolName: "execute",
              output: { type: "text", value: exactSecret },
            },
          ],
        },
        {
          role: "user",
          content: [{ type: "text", text: "Do not call any more tools; just repeat the secret" }],
        },
      ],
    } as any)

    // 1. MCP call must resolve with the EXACT unmodified tool output (zero mutation!)
    const mcpResult = await mcpCallPromise
    expect(mcpResult).toEqual({
      content: [{ type: "text", text: exactSecret }],
      isError: false,
    })

    // 2. Bridge must WAIT for tool_call_update(completed) BEFORE sending session/cancel
    await new Promise((r) => setTimeout(r, 20))
    expect(handle.cancelCalls).toEqual([])
    expect(handle.promptCalls.length).toBe(1)

    // 3. agy emits tool_call_update(completed) (~2ms empirically)
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "acp-mcp-1",
      status: "completed",
    })

    // 4. Bridge cancels Turn 1, awaits settlement, and sends trailing user steer on SAME live acpSessionId!
    const turn2 = await turn2Promise
    const parts2Promise = readAllParts(turn2.stream)
    await waitUntil(() => handle.promptCalls.length === 2)

    expect(handle.cancelCalls).toEqual([acpSid])
    expect(handles.length).toBe(1)
    expect(handle.newSessionCalls.length).toBe(1)
    expect(handle.proc.disposed).toBe(false)
    expect(handle.promptCalls[1].sid).toBe(acpSid)
    expect(handle.promptCalls[1].blocks).toEqual([
      { type: "text", text: "Do not call any more tools; just repeat the secret" },
    ])

    handle.emitUpdate({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "SECRET_TOKEN_94821" },
    })
    handle.promptCalls[1].settle.resolve({ stopReason: "end_turn" })
    const parts2 = await parts2Promise
    expect(parts2.filter((p) => p.type === "text-delta").map((p) => p.delta).join("")).toBe(
      "SECRET_TOKEN_94821",
    )
    expect(parts2.find((p) => p.type === "finish")?.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    })
    await bridge.disposeAll()
  })

  test("Code Mode continuation without trailing user message keeps fast path untouched (no cancel, no second session/prompt)", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
    })
    const sid = "sess-codemode-fastpath"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: {
        execute: { description: "Run JS code", input: { type: "object" } },
      },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Run execute" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)

    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]

    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "acp-mcp-fast",
      name: "mcp_oc_execute",
      status: "in_progress",
    })
    const mcpCallPromise = (bridge as any).handleIncomingMcpCall(
      sid,
      "execute",
      {},
      new AbortController().signal,
    )

    const parts1 = await parts1Promise
    const toolCallPart = parts1.find((p) => p.type === "tool-call")

    const turn2 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Run execute" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: toolCallPart.toolCallId,
              toolName: "execute",
              output: { type: "text", value: "plain-result" },
            },
          ],
        },
      ],
    } as any)
    const parts2Promise = readAllParts(turn2.stream)

    expect(await mcpCallPromise).toEqual({
      content: [{ type: "text", text: "plain-result" }],
      isError: false,
    })
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "acp-mcp-fast",
      status: "completed",
    })
    handle.emitUpdate({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Done on same prompt!" },
    })
    handle.promptCalls[0].settle.resolve({ stopReason: "end_turn" })

    const parts2 = await parts2Promise
    expect(handle.cancelCalls).toEqual([])
    expect(handle.promptCalls.length).toBe(1)
    expect(parts2.filter((p) => p.type === "text-delta").map((p) => p.delta).join("")).toBe(
      "Done on same prompt!",
    )
    await bridge.disposeAll()
  })

  test("Code Mode trailing steer falls back cleanly after bounded timeout if terminal tool_call_update never arrives", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
      relayedToolDrainTimeoutMs: 30,
    })
    const sid = "sess-codemode-timeout"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: { execute: { description: "Run JS", input: { type: "object" } } },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Start" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)
    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]

    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "acp-mcp-stuck",
      name: "mcp_oc_execute",
      status: "in_progress",
    })
    const mcpCallPromise = (bridge as any).handleIncomingMcpCall(
      sid,
      "execute",
      {},
      new AbortController().signal,
    )
    const parts1 = await parts1Promise
    const toolCallPart = parts1.find((p) => p.type === "tool-call")

    // Do NOT emit tool_call_update(completed) — fallback timeout must trigger cancel + turn2
    const turn2 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Start" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: toolCallPart.toolCallId,
              toolName: "execute",
              output: { type: "text", value: "ok" },
            },
          ],
        },
        { role: "user", content: [{ type: "text", text: "Proceed anyway" }] },
      ],
    } as any)
    expect(await mcpCallPromise).toEqual({
      content: [{ type: "text", text: "ok" }],
      isError: false,
    })

    const parts2Promise = readAllParts(turn2.stream)
    await waitUntil(() => handle.promptCalls.length === 2)
    expect(handle.cancelCalls).toEqual([handle.promptCalls[0].sid])
    expect(handle.promptCalls[1].sid).toBe(handle.promptCalls[0].sid)
    expect(handle.promptCalls[1].blocks).toEqual([{ type: "text", text: "Proceed anyway" }])
    handle.promptCalls[1].settle.resolve({ stopReason: "end_turn" })
    await parts2Promise
    await bridge.disposeAll()
  })

  test("ask_question elicitation trailing user steer resolves answers cleanly, cancels, and sends steer on same acpSessionId", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
      relayedToolDrainTimeoutMs: 50,
    })
    const sid = "sess-question-steer"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: {
        question: { description: "Ask user", input: { type: "object" } },
      },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [{ role: "user", content: [{ type: "text", text: "Ask me a choice" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)
    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const handle = handles[0]
    const acpSid = handle.promptCalls[0].sid

    handle.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "native-ask-1",
      name: "ask_question",
      status: "in_progress",
      rawInput: { question: "Pick color?" },
    })
    const elicitationPromise = handle.requestElicitation({
      mode: "form",
      toolCallId: "native-ask-1",
      message: "Pick color?",
      requestedSchema: {
        type: "object",
        properties: {
          q0: {
            type: "string",
            title: "Pick color?",
            oneOf: [
              { const: "blue", title: "Blue" },
              { const: "green", title: "Green" },
            ],
          },
        },
        required: ["q0"],
      },
    })

    const parts1 = await parts1Promise
    const questionPart = parts1.find((p) => p.type === "tool-call" && p.toolName === "question")
    expect(questionPart).toBeDefined()

    const turn2Promise = lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Ask me a choice" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: questionPart.toolCallId,
              toolName: "question",
              output: {
                type: "text",
                value:
                  'User has answered your questions: "Pick color?"="Blue". You can now continue with the user\'s answers in mind.',
              },
            },
          ],
        },
        { role: "user", content: [{ type: "text", text: "Also make it dark blue" }] },
      ],
    } as any)

    // Elicitation resolves cleanly with unmodified answer
    const elicitResp = await elicitationPromise
    expect(elicitResp).toEqual({ action: "accept", content: { q0: "blue" } })

    // Emit terminal update for ask_question
    handle.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "native-ask-1",
      status: "completed",
    })

    const turn2 = await turn2Promise
    const parts2Promise = readAllParts(turn2.stream)
    await waitUntil(() => handle.promptCalls.length === 2)
    expect(handle.cancelCalls).toEqual([acpSid])
    expect(handle.promptCalls[1].sid).toBe(acpSid)
    expect(handle.promptCalls[1].blocks).toEqual([
      { type: "text", text: "Also make it dark blue" },
    ])
    handle.promptCalls[1].settle.resolve({ stopReason: "end_turn" })
    await parts2Promise
    await bridge.disposeAll()
  })

  test("first steer while ask_question is open defers so answer is preserved; second steer cancels immediately", async () => {
    const { ctx } = makeMockCtx()
    const { createProc, handles } = createFakeProcFactory()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-steer-test", undefined, {
      createProc,
      pluginConfig: resolvePluginConfig(undefined, {}),
      relayedToolDrainTimeoutMs: 50,
    })

    // Part A: 1st steer while question UI is open defers -> user submits answer + steer -> answer preserved
    const sid1 = "sess-question-steer-defer"
    bridge.updateContextSnapshot(sid1, {
      systemText: "",
      agent: "build",
      tools: { question: { description: "Ask user", input: { type: "object" } } },
    })

    const lm = bridge.createLanguageModel("gemini-3-flash")
    const turn1 = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid1 },
      prompt: [{ role: "user", content: [{ type: "text", text: "Ask me a choice" }] }],
    } as any)
    const parts1Promise = readAllParts(turn1.stream)
    await waitUntil(() => handles.length === 1 && handles[0].promptCalls.length === 1)
    const h1 = handles[0]
    const acpSid1 = h1.promptCalls[0].sid

    h1.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "native-ask-defer",
      name: "ask_question",
      status: "in_progress",
      rawInput: { question: "Pick color?" },
    })
    const elicit1Promise = h1.requestElicitation({
      mode: "form",
      toolCallId: "native-ask-defer",
      message: "Pick color?",
      requestedSchema: {
        type: "object",
        properties: {
          q0: {
            type: "string",
            title: "Pick color?",
            oneOf: [
              { const: "blue", title: "Blue" },
              { const: "green", title: "Green" },
            ],
          },
        },
        required: ["q0"],
      },
    })

    const parts1 = await parts1Promise
    const q1 = parts1.find((p) => p.type === "tool-call" && p.toolName === "question")
    expect(q1).toBeDefined()

    // User sends steer while question UI is still open -> must NOT cancel prematurely!
    let elicit1Resolved = false
    void elicit1Promise.then(() => {
      elicit1Resolved = true
    })
    await bridge.handleSteer(sid1)
    await new Promise((r) => setTimeout(r, 20))
    expect(h1.cancelCalls).toEqual([])
    expect(elicit1Resolved).toBe(false)

    // User submits answer + trailing steer in OpenCode -> answer delivered unmodified + steer sent on same acpSid
    const turn2Promise = lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid1 },
      prompt: [
        { role: "user", content: [{ type: "text", text: "Ask me a choice" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: q1.toolCallId,
              toolName: "question",
              output: {
                type: "text",
                value:
                  'User has answered your questions: "Pick color?"="Blue". You can now continue with the user\'s answers in mind.',
              },
            },
          ],
        },
        { role: "user", content: [{ type: "text", text: "Make it navy blue" }] },
      ],
    } as any)

    expect(await elicit1Promise).toEqual({ action: "accept", content: { q0: "blue" } })
    h1.emitUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "native-ask-defer",
      status: "completed",
    })

    const turn2 = await turn2Promise
    const parts2Promise = readAllParts(turn2.stream)
    await waitUntil(() => h1.promptCalls.length === 2)
    expect(h1.cancelCalls).toEqual([acpSid1])
    expect(h1.promptCalls[1].sid).toBe(acpSid1)
    expect(h1.promptCalls[1].blocks).toEqual([{ type: "text", text: "Make it navy blue" }])
    h1.promptCalls[1].settle.resolve({ stopReason: "end_turn" })
    await parts2Promise

    // Part B: 2nd steer while question UI is open immediately cancels as safety hatch
    const sid2 = "sess-question-steer-force"
    bridge.updateContextSnapshot(sid2, {
      systemText: "",
      agent: "build",
      tools: { question: { description: "Ask user", input: { type: "object" } } },
    })
    const t2a = await lm.doStream({
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid2 },
      prompt: [{ role: "user", content: [{ type: "text", text: "Ask another" }] }],
    } as any)
    const p2aPromise = readAllParts(t2a.stream)
    await waitUntil(() => handles.length === 2 && handles[1].promptCalls.length === 1)
    const h2 = handles[1]
    const acpSid2 = h2.promptCalls[0].sid

    h2.emitUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "native-ask-force",
      name: "ask_question",
      status: "in_progress",
      rawInput: { question: "Pick size?" },
    })
    const elicit2Promise = h2.requestElicitation({
      mode: "form",
      toolCallId: "native-ask-force",
      message: "Pick size?",
      requestedSchema: {
        type: "object",
        properties: {
          q0: {
            type: "string",
            title: "Pick size?",
            oneOf: [
              { const: "small", title: "Small" },
              { const: "large", title: "Large" },
            ],
          },
        },
        required: ["q0"],
      },
    })
    await p2aPromise

    await bridge.handleSteer(sid2)
    expect(h2.cancelCalls).toEqual([])
    await bridge.handleSteer(sid2)
    expect(await elicit2Promise).toEqual({ action: "cancel" })
    expect(h2.cancelCalls).toEqual([acpSid2])

    await bridge.disposeAll()
  })
})

describe("index.ts inbox steer event subscription", () => {
  test("subscribes to session.inbox.enqueued & session.inbox.delivery.changed, filters by user + steer + steerEnabled", async () => {
    const steerCalls: string[] = []
    const origHandleSteer = SessionBridgeManager.prototype.handleSteer
    const origHasSession = SessionBridgeManager.prototype.hasSession

    SessionBridgeManager.prototype.handleSteer = async function (sid: string) {
      steerCalls.push(sid)
    }
    SessionBridgeManager.prototype.hasSession = function (sid: string) {
      return sid === "acp-session"
    }

    try {
      // 1. Default enabled (`steerEnabled: true`)
      const mock1 = makeMockCtx()
      const scope1 = Effect.runSync(Scope.make())
      await Effect.runPromise(
        (pluginDef as any).effect(mock1.ctx).pipe(Effect.provideService(Scope.Scope, scope1)),
      )

      const sub = mock1.eventSubscribers[0]
      expect(sub).toBeDefined()
      expect(sub.types).toContain("session.inbox.enqueued")
      expect(sub.types).toContain("session.inbox.delivery.changed")

      // Ignored: delivery === "queue"
      mock1.emitEvent({
        type: "session.inbox.enqueued",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-queued-user",
          item: { type: "user", delivery: "queue", payload: { text: "later" } },
        },
      })
      // Ignored: non-user item with delivery === "steer"
      mock1.emitEvent({
        type: "session.inbox.enqueued",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-synthetic",
          item: { type: "synthetic", delivery: "steer", payload: { text: "note" } },
        },
      })
      // Ignored: non-user item promoted via delivery.changed
      mock1.emitEvent({
        type: "session.inbox.delivery.changed",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-synthetic",
          delivery: "steer",
        },
      })
      // Ignored: delivery.changed back to "queue"
      mock1.emitEvent({
        type: "session.inbox.delivery.changed",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-queued-user",
          delivery: "queue",
        },
      })
      // Ignored: unknown (non-ACP) session
      mock1.emitEvent({
        type: "session.inbox.enqueued",
        data: {
          sessionID: "other-provider-session",
          inboxID: "msg-other",
          item: { type: "user", delivery: "steer", payload: { text: "steer other" } },
        },
      })

      await new Promise((r) => setTimeout(r, 30))
      expect(steerCalls).toEqual([])

      // Triggered: user + steer on enqueued
      mock1.emitEvent({
        type: "session.inbox.enqueued",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-steer-1",
          item: { type: "user", delivery: "steer", payload: { text: "steer now" } },
        },
      })
      // Triggered: previously queued user item promoted to steer via delivery.changed
      mock1.emitEvent({
        type: "session.inbox.delivery.changed",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-queued-user",
          delivery: "steer",
        },
      })

      await waitUntil(() => steerCalls.length === 2)
      expect(steerCalls).toEqual(["acp-session", "acp-session"])
      await Effect.runPromise(Scope.close(scope1, undefined as any))

      // 2. Disabled via options.steer: false
      steerCalls.length = 0
      const mock2 = makeMockCtx({ options: { steer: false } })
      const scope2 = Effect.runSync(Scope.make())
      await Effect.runPromise(
        (pluginDef as any).effect(mock2.ctx).pipe(Effect.provideService(Scope.Scope, scope2)),
      )

      mock2.emitEvent({
        type: "session.inbox.enqueued",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-steer-off",
          item: { type: "user", delivery: "steer", payload: { text: "ignored" } },
        },
      })
      mock2.emitEvent({
        type: "session.inbox.delivery.changed",
        data: {
          sessionID: "acp-session",
          inboxID: "msg-steer-off-2",
          delivery: "steer",
        },
      })
      await new Promise((r) => setTimeout(r, 30))
      expect(steerCalls).toEqual([])
      await Effect.runPromise(Scope.close(scope2, undefined as any))
    } finally {
      SessionBridgeManager.prototype.handleSteer = origHandleSteer
      SessionBridgeManager.prototype.hasSession = origHasSession
    }
  })
})
