import { expect, spyOn, test } from "bun:test"
import type { LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { Effect } from "effect"
import {
  extractAcpAutoReview,
  formatAcpAutoReviewNote,
  supportsAcpAutoReview,
  type AcpPermissionOption,
  type AcpPermissionRequestParams,
  type AcpProcess,
  type AcpProcessOptions,
  type AcpPromptResult,
  type AcpSessionUpdate,
} from "../src/acp-client.js"
import { resolvePluginConfig } from "../src/config.js"
import { SessionBridgeManager } from "../src/session-bridge.js"

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

async function readParts(stream: ReadableStream<LanguageModelV3StreamPart>) {
  const parts: LanguageModelV3StreamPart[] = []
  const reader = stream.getReader()
  for (;;) {
    const { done, value } = await reader.read()
    if (done) return parts
    parts.push(value)
  }
}

async function startTurn(options: {
  readonly mode?: "auto" | "turbo"
  readonly pure?: boolean
  readonly permissionAssert?: () => Effect.Effect<void, unknown>
  readonly backgroundTextIdleFlushMs?: number
} = {}) {
  const cwd = process.cwd()
  const sessionID = `turn-permission-${crypto.randomUUID()}`
  const acpSessionID = `${sessionID}-acp`
  const storage = new Map<string, unknown>()
  const approvals: string[] = []
  const approvalInputs: Array<Record<string, any>> = []
  const prompt = deferred<AcpPromptResult>()
  const cancelEntered = deferred<void>()
  const cancelGate = deferred<void>()
  let callbacks!: AcpProcessOptions
  const proc = {
    isClosed: false,
    initialize: async () => ({}),
    authenticate: async () => ({}),
    newSession: async () => ({ sessionId: acpSessionID }),
    setModel: async () => {},
    setMode: async () => {},
    prompt: () => prompt.promise,
    cancel: () => {
      cancelEntered.resolve()
      return cancelGate.promise
    },
    notifyCancel: () => {},
    killImmediate: () => { proc.isClosed = true },
    dispose: async () => {},
  }
  const bridge = new SessionBridgeManager({
    location: { directory: cwd },
    session: { get: () => Effect.succeed({ location: { directory: cwd } }) },
    storage: {
      get: (key: string) => Effect.sync(() => storage.get(key)),
      set: (key: string, value: unknown) => Effect.sync(() => { storage.set(key, value) }),
      remove: (key: string) => Effect.sync(() => { storage.delete(key) }),
    },
    permission: {
      assert: (input: { metadata: { tool: string } }) => {
        approvals.push(input.metadata.tool)
        approvalInputs.push(input)
        return options.permissionAssert?.() ?? Effect.void
      },
    },
  } as any, cwd, undefined, {
    pluginConfig: resolvePluginConfig({ defaultMode: options.mode ?? "ask", steerEnabled: true }, {}),
    createProc: (opts) => {
      callbacks = opts
      return proc as unknown as AcpProcess
    },
    discoverAgyMcps: () => [],
    readPreamble: () => undefined,
    readUsageDbBaseline: () => undefined,
    ...(options.backgroundTextIdleFlushMs !== undefined
      ? { backgroundTextIdleFlushMs: options.backgroundTextIdleFlushMs }
      : {}),
  })
  async function cleanup() {
    cancelGate.resolve()
    prompt.resolve({ stopReason: "end_turn" })
    await bridge.disposeAll()
  }
  try {
    if (options.pure) await bridge.setCodeMode(sessionID, false)
    bridge.updateContextSnapshot(sessionID, {
      systemText: "",
      agent: "build",
      tools: options.pure ? {} : {
        execute: { description: "Run code", input: { type: "object" } },
        question: { description: "Ask a question", input: { type: "object" } },
      },
    })
    const model = bridge.createLanguageModel("gemini-4-neon")
    const headers = { "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID }
    const user: LanguageModelV3Prompt[number] = { role: "user", content: [{ type: "text", text: "Use a tool" }] }
    const { stream } = await model.doStream({ headers, prompt: [user] })
    const session = bridge["sessions"].get(sessionID)!
    return {
      bridge, sessionID, session, turn: session.activeTurn!, proc, storage, approvals, approvalInputs,
      stream, model, headers, user, prompt, cancelEntered, cancelGate, cleanup,
      emit: (update: AcpSessionUpdate) => callbacks.onUpdate!(acpSessionID, update),
      rawPermission: (params: unknown) => callbacks.onPermissionRequest!(params as AcpPermissionRequestParams),
      permission: (
        name: string,
        options?: readonly AcpPermissionOption[],
        extra?: Partial<AcpPermissionRequestParams>,
      ) => callbacks.onPermissionRequest!({
        sessionId: acpSessionID,
        ...extra,
        toolCall: { toolCallId: "permission-tool", name, ...(extra?.toolCall ?? {}) },
        options: options ?? [{ kind: "allow_once", optionId: "allow" }, { kind: "reject_once", optionId: "deny" }],
      }),
      elicit: (toolCallId?: string) => callbacks.onElicitation!({
        sessionId: acpSessionID, toolCallId, mode: "form", message: "Pick a color",
        requestedSchema: {
          type: "object",
          properties: {
            q0: {
              type: "string",
              title: "Pick a color",
              oneOf: [{ const: "blue", title: "Blue" }, { const: "green", title: "Green" }],
            },
          },
          required: ["q0"],
        },
      }),
      relay: (signal = new AbortController().signal) =>
        bridge["handleIncomingMcpCall"](sessionID, "execute", {}, signal),
    }
  } catch (error) {
    await cleanup()
    throw error
  }
}

test("Ask and auto approvals prefer allow_once regardless of wire order", async () => {
  const once = { kind: "allow_once", optionId: "once" }
  const always = { kind: "allow_always", optionId: "always" }
  const reject = { kind: "reject_once", optionId: "reject" }
  for (const mode of ["ask", "auto"] as const) {
    const turn = await startTurn(mode === "ask" ? {} : { mode })
    try {
      expect(await turn.permission("local-tool", [always, reject, once])).toEqual({ outcome: "selected", optionId: "once" })
      expect(await turn.permission("local-tool", [reject, always])).toEqual({ outcome: "cancelled" })
      expect(await turn.permission("local-tool", [reject])).toEqual({ outcome: "cancelled" })
    } finally {
      await turn.cleanup()
    }
  }
})

test("ask mode approves native oc_* tools through OpenCode and emits only their ACP tool cards", async () => {
  const run = await startTurn()
  try {
    expect(await run.permission("mcp_oc_db_drop")).toEqual({ outcome: "selected", optionId: "allow" })
    expect(await run.permission("mcp_oc_execute")).toEqual({ outcome: "selected", optionId: "allow" })
    expect(run.approvals).toEqual(["mcp_oc_db_drop"])

    run.emit({ sessionUpdate: "tool_call", toolCallId: "native", name: "mcp_oc_db_drop", status: "in_progress" })
    run.emit({ sessionUpdate: "tool_call", toolCallId: "relay", name: "mcp_oc_execute", status: "in_progress" })
    run.emit({ sessionUpdate: "tool_call_update", toolCallId: "relay", status: "completed" })
    run.emit({ sessionUpdate: "tool_call_update", toolCallId: "native", status: "completed" })
    run.prompt.resolve({ stopReason: "end_turn" })
    const parts = await readParts(run.stream)
    expect(parts.filter((part) => part.type === "tool-call")).toEqual([
      expect.objectContaining({ toolCallId: "native", providerExecuted: true }),
    ])
    expect(parts.filter((part) => part.type === "tool-result").map((part) => part.toolCallId)).toEqual(["native"])
  } finally {
    await run.cleanup()
  }
})

test("Pure ACP without a relay respects a denied permission for mcp_oc_execute", async () => {
  const run = await startTurn({ pure: true, permissionAssert: () => Effect.fail("denied") })
  try {
    expect(await run.permission("mcp_oc_execute")).toEqual({ outcome: "selected", optionId: "deny" })
    expect(run.approvals).toEqual(["mcp_oc_execute"])
  } finally {
    await run.cleanup()
  }
})

test("interrupt errors and closes the old stream without clearing a replacement turn", async () => {
  const run = await startTurn()
  try {
    const replacement = {
      ...run.turn,
      bufferedParts: [] as LanguageModelV3StreamPart[],
      controller: undefined,
      controllerCleanup: undefined,
    }
    const interrupt = run.bridge.handleInterrupt(run.sessionID, "Cancelled for replacement")
    await run.cancelEntered.promise
    run.session.activeTurn = replacement
    run.cancelGate.resolve()
    await interrupt

    expect(await readParts(run.stream)).toContainEqual({
      type: "error", error: new Error("Cancelled for replacement"),
    })
    expect(run.session.activeTurn).toBe(replacement)
    run.emit({ sessionUpdate: "agent_message_chunk", content: { type: "text", text: "new turn" } })
    expect(replacement.bufferedParts).toContainEqual(expect.objectContaining({ type: "text-delta", delta: "new turn" }))
  } finally {
    await run.cleanup()
  }
})

test.each(["interrupt", "steer"] as const)("%s rejects late MCP and elicitation before registering them", async (stop) => {
  const run = await startTurn({ mode: stop === "interrupt" ? "auto" : "turbo" })
  try {
    const stopping = stop === "interrupt"
      ? run.bridge.handleInterrupt(run.sessionID)
      : run.bridge.handleSteer(run.sessionID)
    await run.cancelEntered.promise

    const relay = run.relay()
    const elicitation = run.elicit()
    expect(run.turn.pendingMcpCalls.size).toBe(0)
    expect(run.turn.flushTimer).toBeUndefined()
    expect(await relay).toMatchObject({ isError: true })
    expect(await elicitation).toEqual({ action: "cancel" })
    expect(await run.permission("mcp_oc_execute")).toEqual({ outcome: "cancelled" })
    expect(await run.permission("mcp_oc_db_drop")).toEqual({ outcome: "cancelled" })
    expect(run.approvals).toEqual([])

    run.cancelGate.resolve()
    await stopping
    expect((await readParts(run.stream)).filter((part) => part.type.startsWith("tool-"))).toEqual([])
  } finally {
    await run.cleanup()
  }
})

test("a terminal flush rejects only unsent relay calls even with no controller", async () => {
  const run = await startTurn()
  try {
    const dispatched = run.relay()
    run.bridge["tryFlushToolCalls"](run.session, run.turn)
    expect(run.turn.controller).toBeUndefined()
    const signal = new AbortController().signal
    const removeAbortListener = spyOn(signal, "removeEventListener")
    const unsent = run.relay(signal)
    run.turn.abortedOnApiError = true
    run.bridge["tryFlushToolCalls"](run.session, run.turn)
    expect(run.turn.pendingMcpCalls.size).toBe(1)
    expect(run.turn.dispatchedCallIds.size).toBe(1)
    expect(removeAbortListener).toHaveBeenCalledWith("abort", expect.any(Function))
    expect(await unsent).toEqual({
      content: [{ type: "text", text: "Turn ended before OpenCode tool dispatch." }],
      isError: true,
    })
    const stopping = run.bridge.handleInterrupt(run.sessionID)
    run.cancelGate.resolve()
    await stopping
    expect(await dispatched).toMatchObject({ isError: true })
  } finally {
    await run.cleanup()
  }
})

test("trailing steer returns the matched tool result before draining queued calls", async () => {
  const run = await startTurn()
  try {
    run.emit({ sessionUpdate: "tool_call", toolCallId: "acp-relay", name: "mcp_oc_execute", status: "in_progress" })
    const matched = run.relay()
    run.bridge["tryFlushToolCalls"](run.session, run.turn)
    const call = (await readParts(run.stream)).find((part) => part.type === "tool-call")
    if (!call) throw new Error("OpenCode relay call was not emitted")

    const queued = run.relay()
    const followup = run.model.doStream({
      headers: run.headers,
      prompt: [run.user, {
        role: "tool", content: [{
          type: "tool-result", toolCallId: call.toolCallId, toolName: "execute",
          output: { type: "text", value: "original result" },
        }],
      }, { role: "user", content: [{ type: "text", text: "Change direction" }] }],
    })
    expect(await matched).toEqual({ content: [{ type: "text", text: "original result" }], isError: false })
    expect(run.turn.handingOffSteer).toBe(true)
    expect(run.turn.steered).toBeUndefined()
    expect(run.turn.pendingMcpCalls.size).toBe(1)
    expect(await run.relay()).toMatchObject({ isError: true })

    run.emit({ sessionUpdate: "tool_call_update", toolCallId: "acp-relay", status: "completed" })
    await run.cancelEntered.promise
    expect(run.turn.steered).toBe(true)
    expect(run.turn.pendingMcpCalls.size).toBe(0)
    expect(await queued).toEqual({ content: [{ type: "text", text: "Turn steered by user." }], isError: true })
    run.prompt.resolve({ stopReason: "end_turn" })
    run.cancelGate.resolve()
    await readParts((await followup).stream)
  } finally {
    await run.cleanup()
  }
})

test("a settled prompt can still flush a question in a non-terminal turn", async () => {
  const run = await startTurn()
  try {
    run.emit({ sessionUpdate: "tool_call", toolCallId: "ask", name: "ask_question", status: "in_progress" })
    run.turn.promptSettled = true
    const elicitation = run.elicit("ask")
    run.bridge["tryFlushToolCalls"](run.session, run.turn)
    expect(run.turn.controller).toBeUndefined()
    const question = (await readParts(run.stream)).find((part) => part.type === "tool-call" && part.toolName === "question")
    if (!question || question.type !== "tool-call") throw new Error("OpenCode question was not emitted")
    const { stream } = await run.model.doStream({
      headers: run.headers,
      prompt: [run.user, { role: "tool", content: [{
        type: "tool-result", toolCallId: question.toolCallId, toolName: "question",
        output: {
          type: "text",
          value: 'User has answered your questions: "Pick a color"="Blue". You can now continue with the user\'s answers in mind.',
        },
      }] }],
    })
    expect(await elicitation).toEqual({ action: "accept", content: { q0: "blue" } })
    await readParts(stream)
  } finally {
    await run.cleanup()
  }
})

test("generic prompt rejection cancels the ACP approval and interrupts the host Effect", async () => {
  const started = deferred<void>()
  const interrupted = deferred<void>()
  const run = await startTurn({
    permissionAssert: () => Effect.sync(() => started.resolve()).pipe(
      Effect.andThen(Effect.never),
      Effect.onInterrupt(() => Effect.sync(() => interrupted.resolve())),
    ),
  })
  try {
    const permission = run.permission("mcp_oc_db_drop")
    await started.promise
    run.prompt.reject(new Error("Generic prompt failure"))

    expect(await readParts(run.stream)).toContainEqual({ type: "error", error: new Error("Generic prompt failure") })
    expect(run.turn.pendingPermissionCancels.size).toBe(0)
    expect(await permission).toEqual({ outcome: "cancelled" })
    await interrupted.promise
  } finally {
    await run.cleanup()
  }
})

test("a late global error cannot remove the replacement proc's stored session or preamble", async () => {
  const run = await startTurn()
  try {
    const replacement = { ...run.proc } as unknown as AcpProcess
    run.session.proc = replacement
    run.session.acpSessionId = "replacement-acp"
    const sessionKey = `antigravity-acp:session:${run.sessionID}`
    const preambleKey = `antigravity-acp:preamble:${run.sessionID}`
    run.storage.set(sessionKey, "replacement-acp")
    run.storage.set(preambleKey, "replacement-acp")
    run.prompt.reject(new Error("PERMISSION_DENIED (code 403): forbidden"))

    const parts = await readParts(run.stream)
    expect(parts).toContainEqual(expect.objectContaining({
      type: "finish", finishReason: { unified: "stop", raw: "api_error_halted" },
    }))
    expect(run.proc.isClosed).toBe(true)
    expect(run.session.proc).toBe(replacement)
    expect(run.storage.get(sessionKey)).toBe("replacement-acp")
    expect(run.storage.get(preambleKey)).toBe("replacement-acp")
  } finally {
    await run.cleanup()
  }
})

test("closes open text block after idle while a native background tool is still running", async () => {
  const run = await startTurn({ mode: "auto", backgroundTextIdleFlushMs: 25 })
  const reader = run.stream.getReader()
  const received: LanguageModelV3StreamPart[] = []
  const pump = (async () => {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      received.push(value)
    }
  })()
  try {
    run.emit({
      sessionUpdate: "tool_call",
      toolCallId: "bg_cmd_1",
      name: "run_command",
      kind: "execute",
      status: "in_progress",
      rawInput: { CommandLine: "pnpm test:e2e" },
    })
    run.emit({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Build passed.\n\nRunning E2E in background." },
    })

    await Bun.sleep(60)
    expect(received.some((part) => part.type === "text-end")).toBe(true)
    const firstTextStart = received.find((part) => part.type === "text-start")
    const firstTextEnd = received.find((part) => part.type === "text-end")
    expect(firstTextStart?.type === "text-start" && firstTextEnd?.type === "text-end" && firstTextStart.id === firstTextEnd.id).toBe(true)

    run.emit({
      sessionUpdate: "tool_call_update",
      toolCallId: "bg_cmd_1",
      status: "completed",
      rawOutput: { output: "all passed" },
    })
    run.emit({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "E2E finished." },
    })
    run.prompt.resolve({ stopReason: "end_turn" })
    await pump

    const textStarts = received.filter((part) => part.type === "text-start")
    const textEnds = received.filter((part) => part.type === "text-end")
    expect(textStarts).toHaveLength(2)
    expect(textEnds).toHaveLength(2)
    expect(textStarts[0].type === "text-start" && textStarts[1].type === "text-start" && textStarts[0].id !== textStarts[1].id).toBe(true)
  } finally {
    await run.cleanup()
    await pump
  }
})

test("does not split normal text streaming when no native background tool is running", async () => {
  const run = await startTurn({ mode: "auto", backgroundTextIdleFlushMs: 25 })
  const reader = run.stream.getReader()
  const received: LanguageModelV3StreamPart[] = []
  const pump = (async () => {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      received.push(value)
    }
  })()
  try {
    run.emit({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Part one " },
    })
    await Bun.sleep(60)
    expect(received.some((part) => part.type === "text-end")).toBe(false)

    run.emit({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "part two." },
    })
    run.prompt.resolve({ stopReason: "end_turn" })
    await pump

    expect(received.filter((part) => part.type === "text-start")).toHaveLength(1)
    expect(received.filter((part) => part.type === "text-end")).toHaveLength(1)
  } finally {
    await run.cleanup()
    await pump
  }
})

test("closes open interim text block before emitting tool-result when a background tool completes", async () => {
  const run = await startTurn({ mode: "auto", backgroundTextIdleFlushMs: 10_000 })
  try {
    run.emit({
      sessionUpdate: "tool_call",
      toolCallId: "bg_cmd_2",
      name: "run_command",
      kind: "execute",
      status: "in_progress",
      rawInput: { CommandLine: "pnpm test" },
    })
    run.emit({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Running tests..." },
    })
    run.emit({
      sessionUpdate: "tool_call_update",
      toolCallId: "bg_cmd_2",
      status: "completed",
      rawOutput: { output: "ok" },
    })
    run.emit({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "Done." },
    })
    run.prompt.resolve({ stopReason: "end_turn" })

    const parts = await readParts(run.stream)
    const firstTextEndIdx = parts.findIndex((part) => part.type === "text-end")
    const toolResultIdx = parts.findIndex((part) => part.type === "tool-result")
    const secondTextStartIdx = parts.findIndex((part, idx) => idx > toolResultIdx && part.type === "text-start")
    expect(firstTextEndIdx).toBeGreaterThan(-1)
    expect(toolResultIdx).toBeGreaterThan(firstTextEndIdx)
    expect(secondTextStartIdx).toBeGreaterThan(toolResultIdx)
  } finally {
    await run.cleanup()
  }
})

test("supportsAcpAutoReview and extractAcpAutoReview parse agy 1.5.25 autoReview capabilities and metadata", () => {
  expect(supportsAcpAutoReview(undefined)).toBe(false)
  expect(supportsAcpAutoReview({ _meta: { antigravity: {} } })).toBe(false)
  expect(supportsAcpAutoReview({ _meta: { antigravity: { autoReview: false } } })).toBe(false)
  expect(supportsAcpAutoReview({ _meta: { antigravity: { autoReview: { supported: false } } } })).toBe(false)
  expect(supportsAcpAutoReview({ _meta: { antigravity: { autoReview: true } } })).toBe(true)
  expect(supportsAcpAutoReview({ _meta: { antigravity: { autoReview: { enabled: true } } } })).toBe(true)
  expect(supportsAcpAutoReview({ _meta: { antigravity: { autoReview: {} } } })).toBe(true)

  const escalated = extractAcpAutoReview({
    _meta: {
      antigravity: {
        autoReview: {
          decision: "escalated",
          trigger: "sensitive_path",
          reason: "Editing .env requires explicit approval",
        },
      },
    },
  })
  expect(escalated).toEqual({
    escalated: true,
    decision: "escalated",
    trigger: "sensitive_path",
    reason: "Editing .env requires explicit approval",
    raw: {
      decision: "escalated",
      trigger: "sensitive_path",
      reason: "Editing .env requires explicit approval",
    },
  })
  expect(formatAcpAutoReviewNote(escalated!)).toBe(
    "Auto-review escalation (sensitive_path: Editing .env requires explicit approval)",
  )

  const autoApproved = extractAcpAutoReview({
    _meta: {
      antigravity: {
        autoReview: {
          autoApproved: true,
          decision: "auto_approved",
        },
      },
    },
  })
  expect(autoApproved).toEqual({
    escalated: false,
    decision: "auto_approved",
    raw: {
      autoApproved: true,
      decision: "auto_approved",
    },
  })

  // Also supports toolCall._meta.antigravity.autoReview nesting on permission requests.
  const nested = extractAcpAutoReview({
    toolCall: {
      name: "write_file",
      _meta: {
        antigravity: {
          autoReview: {
            escalationTrigger: "ask_rule",
            message: "Matched user Ask rule for .git/config",
          },
        },
      },
    },
  })
  expect(nested).toMatchObject({
    escalated: true,
    trigger: "ask_rule",
    reason: "Matched user Ask rule for .git/config",
  })
})

test("auto mode forwards escalated session/request_permission to OpenCode approval with autoReview details and respects denial", async () => {
  const denied = await startTurn({ mode: "auto", permissionAssert: () => Effect.fail("denied") })
  try {
    // Registered OpenCode relay tool still bypasses ACP-side prompt because OpenCode enforces its own policy.
    expect(await denied.permission("mcp_oc_execute")).toEqual({ outcome: "selected", optionId: "allow" })
    expect(denied.approvals).toEqual([])

    // Escalated native tool in auto mode MUST reach ctx.permission.assert and return deny when rejected.
    const outcome = await denied.permission("edit_file", undefined, {
      toolCall: {
        name: "edit_file",
        kind: "edit",
        locations: [{ path: "/repo/.env" }],
        rawInput: { Path: "/repo/.env" },
      },
      _meta: {
        antigravity: {
          autoReview: {
            decision: "escalated",
            trigger: "sensitive_path",
            reason: "Sensitive file .env requires user approval",
          },
        },
      },
    })
    expect(outcome).toEqual({ outcome: "selected", optionId: "deny" })
    expect(denied.approvals).toEqual(["edit_file"])
    expect(denied.approvalInputs[0].resources).toEqual(["/repo/.env"])
    expect(denied.approvalInputs[0].metadata).toMatchObject({
      tool: "edit_file",
      autoReviewTrigger: "sensitive_path",
      autoReviewReason: "Sensitive file .env requires user approval",
      autoReviewDecision: "escalated",
      autoReviewEscalated: true,
      description: "Auto-review escalation (sensitive_path: Sensitive file .env requires user approval)",
      content: "Auto-review escalation (sensitive_path: Sensitive file .env requires user approval)",
      autoReview: {
        decision: "escalated",
        trigger: "sensitive_path",
        reason: "Sensitive file .env requires user approval",
      },
    })

    // Even without 1.5.25 autoReview metadata (e.g. agy 1.5.24 sensitive path / Ask rule),
    // auto mode still forwards session/request_permission instead of silently approving.
    const legacyOutcome = await denied.permission("write_file")
    expect(legacyOutcome).toEqual({ outcome: "selected", optionId: "deny" })
    expect(denied.approvals).toEqual(["edit_file", "write_file"])
  } finally {
    await denied.cleanup()
  }

  // Turbo mode still auto-approves without hitting ctx.permission.assert.
  const turbo = await startTurn({ mode: "turbo", permissionAssert: () => Effect.fail("denied") })
  try {
    expect(
      await turbo.permission("edit_file", undefined, {
        _meta: { antigravity: { autoReview: { decision: "escalated", trigger: "sensitive_path" } } },
      }),
    ).toEqual({ outcome: "selected", optionId: "allow" })
    expect(turbo.approvals).toEqual([])
  } finally {
    await turbo.cleanup()
  }
})

test("tool_call notifications propagate autoReview metadata to stream parts without polluting non-autoReview calls", async () => {
  const run = await startTurn({ mode: "auto" })
  try {
    run.emit({
      sessionUpdate: "tool_call",
      toolCallId: "tc-auto",
      name: "read_file",
      kind: "read",
      status: "in_progress",
      rawInput: { Path: "/repo/README.md" },
      _meta: {
        antigravity: {
          autoReview: {
            autoApproved: true,
            decision: "auto_approved",
          },
        },
      },
    })
    run.emit({
      sessionUpdate: "tool_call_update",
      toolCallId: "tc-auto",
      status: "completed",
      rawOutput: { content: "ok" },
    })
    run.emit({
      sessionUpdate: "tool_call",
      toolCallId: "tc-escalated",
      name: "edit_file",
      kind: "edit",
      status: "in_progress",
      rawInput: { Path: "/repo/.env" },
      _meta: {
        antigravity: {
          autoReview: {
            decision: "escalated",
            trigger: "sensitive_path",
            reason: "Protected path .env",
          },
        },
      },
    })
    run.emit({
      sessionUpdate: "tool_call_update",
      toolCallId: "tc-escalated",
      status: "completed",
      rawOutput: { content: "done" },
    })
    run.emit({
      sessionUpdate: "tool_call",
      toolCallId: "tc-plain",
      name: "list_dir",
      kind: "read",
      status: "in_progress",
      rawInput: { Path: "/repo" },
    })
    run.emit({
      sessionUpdate: "tool_call_update",
      toolCallId: "tc-plain",
      status: "completed",
      rawOutput: { content: "entries" },
    })
    run.prompt.resolve({ stopReason: "end_turn" })

    const parts = await readParts(run.stream)
    const toolCalls = parts.filter((p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> => p.type === "tool-call")
    expect(toolCalls).toHaveLength(3)
    expect(toolCalls[0].providerMetadata).toEqual({
      "antigravity-acp": {
        acp: true,
        autoReview: {
          escalated: false,
          decision: "auto_approved",
          raw: { autoApproved: true, decision: "auto_approved" },
        },
      },
    })
    expect(toolCalls[1].providerMetadata).toEqual({
      "antigravity-acp": {
        acp: true,
        autoReview: {
          escalated: true,
          decision: "escalated",
          trigger: "sensitive_path",
          reason: "Protected path .env",
          raw: {
            decision: "escalated",
            trigger: "sensitive_path",
            reason: "Protected path .env",
          },
        },
      },
    })
    expect(toolCalls[2].providerMetadata).toEqual({
      "antigravity-acp": { acp: true },
    })
  } finally {
    await run.cleanup()
  }
})


test("permission boundary rejects malformed, foreign and stale requests before approval", async () => {
  const run = await startTurn({ mode: "auto" })
  const valid = {
    sessionId: run.session.acpSessionId,
    toolCall: { toolCallId: "native-edit", name: "edit_file", kind: "edit" },
    options: [{ kind: "allow_once", optionId: "allow" }, { kind: "reject_once", optionId: "deny" }],
  }
  try {
    const bad = [
      null, [], {}, { ...valid, sessionId: "foreign" }, { ...valid, sessionId: undefined },
      { ...valid, toolCall: [] }, { ...valid, toolCall: { name: "edit_file" } },
      { ...valid, options: [] }, { ...valid, options: [null] },
      { ...valid, options: [{ kind: "allow_once", optionId: " " }] },
      { ...valid, options: [valid.options[0], valid.options[0]] },
      { ...valid, options: [{ kind: "allow_always", optionId: "allow" }] },
      { ...valid, options: [{ optionId: "approve" }] },
    ]
    for (const params of bad) {
      expect(await run.rawPermission(params)).toEqual({ outcome: "cancelled" })
    }
    expect(run.approvals).toEqual([])
    const snapshot = run.session.contextSnapshot
    run.session.contextSnapshot = undefined
    expect(await run.rawPermission(valid)).toEqual({ outcome: "cancelled" })
    run.session.contextSnapshot = snapshot

    const owner = run.session.proc
    run.session.proc = { ...run.proc } as unknown as AcpProcess
    expect(await run.rawPermission(valid)).toEqual({ outcome: "cancelled" })
    run.session.proc = owner

    expect(await run.rawPermission(valid)).toEqual({ outcome: "selected", optionId: "allow" })
    expect(run.approvals).toEqual(["edit_file"])
    run.prompt.resolve({ stopReason: "end_turn" })
    await readParts(run.stream)
    expect(await run.rawPermission(valid)).toEqual({ outcome: "cancelled" })
    expect(run.approvals).toEqual(["edit_file"])
  } finally {
    await run.cleanup()
  }
})

test("permission approval is discarded if the process changes while the host decides", async () => {
  const entered = deferred<void>()
  const approved = deferred<void>()
  const run = await startTurn({
    permissionAssert: () => Effect.promise(async () => {
      entered.resolve()
      await approved.promise
    }),
  })
  const owner = run.session.proc
  try {
    const pending = run.permission("edit_file")
    await entered.promise
    run.session.proc = { ...run.proc } as unknown as AcpProcess
    approved.resolve()
    expect(await pending).toEqual({ outcome: "cancelled" })
  } finally {
    run.session.proc = owner
    approved.resolve()
    await run.cleanup()
  }
})
