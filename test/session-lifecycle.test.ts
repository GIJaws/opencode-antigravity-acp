import { afterEach, expect, mock, test } from "bun:test"
import { mkdtempSync, readFileSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Effect } from "effect"
import type { AcpContentBlock, AcpProcess, AcpProcessOptions, AcpPromptResult } from "../src/acp-client.js"
import { AcpSessionLeaseManager } from "../src/acp-session-lease.js"
import { resolvePluginConfig } from "../src/config.js"
import { ACP_NOTICE_METADATA_SOURCE, ACP_PROVIDER_ID, isNonRetryableAcpError, TEXT_ONLY_HANDOFF_HEADER } from "../src/history-sanitizer.js"
import { SessionBridgeManager } from "../src/session-bridge.js"

const SESSION_ID = "ses-lifecycle"
const STORAGE_KEY = `antigravity-acp:session:${SESSION_ID}`

type Prompt = Parameters<ReturnType<SessionBridgeManager["createLanguageModel"]>["doStream"]>[0]["prompt"]

function user(text: string): Prompt[number] {
  return { role: "user", content: [{ type: "text", text }] }
}

const history: Prompt = [
  user("Earlier request"),
  {
    role: "assistant",
    content: [{ type: "text", text: "Earlier ACP answer" }],
    providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
  },
  user("Continue"),
]

function fakeProc(seq: number, callbacks: AcpProcessOptions) {
  let nextSession = 0
  return {
    isClosed: false,
    supportsSystemPromptAppend: () => true,
    supportsSessionFork: () => true,
    initialize: async () => {},
    authenticate: async () => {},
    newSession: mock(async () => ({ sessionId: `acp-${seq}-${++nextSession}` })),
    resumeSession: mock(async (_input: { sessionId: string }): Promise<{ sessionId: string }> => {
      throw new Error("no session to resume")
    }),
    forkSession: mock(async (_input: Parameters<AcpProcess["forkSession"]>[0]) => ({
      sessionId: `acp-fork-${seq}`,
    })),
    closeSession: mock(async (_id: string) => {}),
    setModel: mock(async (_id: string, _model: string) => {}),
    setMode: mock(async (_id: string, _mode: string) => {}),
    setConfigOption: mock(async (_id: string, _option: string, _value: string) => {}),
    prompt: mock(async (_id: string, _blocks: readonly AcpContentBlock[]): Promise<AcpPromptResult> => ({ stopReason: "end_turn" })),
    callbacks,
    async dispose() {
      this.isClosed = true
    },
  }
}

const fixtures: Array<() => Promise<void>> = []
afterEach(async () => {
  for (const cleanup of fixtures.splice(0)) await cleanup()
})

function setup(
  beforeStorageSet?: (id: string) => Promise<void> | undefined,
  configureProc?: (proc: ReturnType<typeof fakeProc>, sequence: number) => void,
) {
  const cwd = mkdtempSync(join(tmpdir(), "acp-session-lifecycle-"))
  const lease = new AcpSessionLeaseManager({ leaseDir: join(cwd, "leases"), isPidAlive: () => true })
  const procs: ReturnType<typeof fakeProc>[] = []
  const storage = new Map<string, unknown>()
  const writes: string[] = []
  const contexts = new Map<string, readonly any[]>()
  const forks = new Map<string, { sessionID: string; boundary: { type: "before" | "through"; messageID: string } }>()
  const listEntries = mock(async (): Promise<Array<{ key: string; value: string }>> => [])
  const ctx: any = {
    storage: {
      get: (key: string) => Effect.sync(() => storage.get(key)),
      set: (key: string, value: unknown) => Effect.promise(async () => {
        if (key === STORAGE_KEY) {
          await beforeStorageSet?.(String(value))
          writes.push(`set:${value}`)
        }
        storage.set(key, value)
      }),
      remove: (key: string) => Effect.sync(() => {
        if (key === STORAGE_KEY) writes.push("remove")
        storage.delete(key)
      }),
    },
    session: {
      get: ({ sessionID }: { sessionID: string }) => Effect.succeed({
        location: { directory: cwd },
        fork: forks.get(sessionID),
      }),
      context: ({ sessionID }: { sessionID: string }) => Effect.succeed(contexts.get(sessionID) ?? []),
      instructions: { entry: { list: () => Effect.tryPromise(() => listEntries()) } },
    },
  }
  let warmReady: (() => void) | undefined
  const bridge = new SessionBridgeManager(ctx, cwd, (id) => {
    if (warmReady && id === SESSION_ID && bridge.getState(id).connected) warmReady()
  }, {
    sessionLease: lease,
    pluginConfig: resolvePluginConfig(undefined, {}),
    discoverAgyMcps: () => [],
    readPreamble: () => undefined,
    readUsageDbBaseline: () => undefined,
    readUsageDbDelta: () => undefined,
    createProc: (callbacks) => {
      const proc = fakeProc(procs.length, callbacks)
      configureProc?.(proc, procs.length)
      procs.push(proc)
      return proc as unknown as AcpProcess
    },
  })
  fixtures.push(async () => {
    try {
      await bridge.disposeAll()
    } finally {
      rmSync(cwd, { force: true, recursive: true })
    }
  })
  const lm = bridge.createLanguageModel("gemini-4-neon")
  const s = (bridge as any).getOrCreateSession(SESSION_ID)
  return {
    bridge, lease, procs, storage, writes, listEntries, contexts, forks,
    ensure: (opts?: { retryOnStale: boolean }) => (bridge as any).ensureAcpSession(s, opts),
    changeTools: () => bridge.updateContextSnapshot(SESSION_ID, {
      systemText: "",
      agent: "build",
      tools: { execute: { description: "Run JavaScript", input: { type: "object" } } },
    }),
    async warm() {
      const ready = Promise.withResolvers<void>()
      warmReady = ready.resolve
      await bridge.warmSession(SESSION_ID)
      await ready.promise
      warmReady = undefined
    },
    async turn(prompt: Prompt, sessionID = SESSION_ID, variant?: string) {
      const { stream } = await lm.doStream({ prompt, headers: {
        "x-opencode-request-kind": "primary", "x-opencode-session-id": sessionID,
        ...(variant ? { "x-opencode-variant": variant } : {}),
      } })
      return await Array.fromAsync(stream)
    },
  }
}

test("concurrent ensures join a single in-place refresh", async () => {
  const h = setup()
  await h.ensure()
  h.changeTools()
  const proc = h.procs[0]
  const entered = Promise.withResolvers<void>()
  const resume = Promise.withResolvers<void>()
  proc.newSession.mockImplementationOnce(async () => {
    entered.resolve()
    await resume.promise
    return { sessionId: "acp-refreshed" }
  })
  const first = h.ensure()
  await entered.promise
  const second = h.ensure()
  await Bun.sleep(0)
  resume.resolve()

  const results = await Promise.all([first, second])
  expect(results.map((result) => result.acpSessionId)).toEqual(["acp-refreshed", "acp-refreshed"])
  expect(results.every((result) => result.proc === proc)).toBe(true)
  expect(proc.newSession).toHaveBeenCalledTimes(2) // original plus exactly one refresh
  expect(proc.closeSession.mock.calls).toEqual([["acp-0-1"]])
  expect(h.lease.heldCount).toBe(1)
  expect(h.lease.hasLease("acp-refreshed")).toBe(true)
})

test.each(["session/new", "storage.set"] as const)("reset invalidates an in-place refresh waiting at %s", async (phase) => {
  const entered = Promise.withResolvers<void>()
  const resume = Promise.withResolvers<void>()
  const pause = () => {
    entered.resolve()
    return resume.promise
  }
  const invalidatedId = "acp-invalidated"
  const h = setup((id) => phase === "storage.set" && id === invalidatedId ? pause() : undefined)
  await h.ensure()
  h.changeTools()
  const oldProc = h.procs[0]
  oldProc.newSession.mockImplementationOnce(async () => {
    if (phase === "session/new") await pause()
    return { sessionId: invalidatedId }
  })

  const foreground = h.ensure()
  await entered.promise
  const background = h.ensure({ retryOnStale: false }).catch((err: unknown) => err)
  await Bun.sleep(0)
  const reset = h.bridge.resetSession(SESSION_ID)
  resume.resolve()
  await reset
  expect(await background).toBeInstanceOf(Error)
  const result = await foreground

  expect(oldProc.isClosed).toBe(true)
  expect(result.proc).toBe(h.procs[1])
  expect(result.proc.isClosed).toBe(false)
  expect(result.acpSessionId).toBe("acp-1-1")
  expect(h.writes).toEqual([
    "set:acp-0-1",
    ...(phase === "storage.set" ? [`set:${invalidatedId}`] : []),
    "remove",
    "set:acp-1-1",
  ])
  expect(h.storage.get(STORAGE_KEY)).toBe("acp-1-1")
  expect(oldProc.closeSession.mock.calls).toEqual([["acp-0-1"], [invalidatedId]])
  expect(h.lease.hasLease(invalidatedId)).toBe(false)
  expect(h.lease.heldCount).toBe(1)
})

test("refresh leaves a contended ID untouched and hands off to a leased isolated session", async () => {
  const h = setup()
  await h.ensure()
  h.changeTools()
  const foreign = new AcpSessionLeaseManager({ leaseDir: h.lease.leaseDir, pid: h.lease.pid + 1 })
  expect(foreign.tryAcquire("acp-contended", "ses-foreign").acquired).toBe(true)
  const lockPath = foreign.lockPathFor("acp-contended")
  const foreignRecord = readFileSync(lockPath, "utf8")
  const proc = h.procs[0]
  proc.newSession
    .mockResolvedValueOnce({ sessionId: "acp-contended" })
    .mockResolvedValueOnce({ sessionId: "acp-isolated" })

  const refreshed = await h.ensure()
  expect(refreshed.acpSessionId).toBe("acp-isolated")
  expect(h.bridge.getState(SESSION_ID).lastError).toContain("acp-contended")
  expect(proc.closeSession.mock.calls).toEqual([["acp-0-1"]])
  expect(proc.resumeSession).not.toHaveBeenCalled()
  expect(h.writes).toEqual(["set:acp-0-1", "set:acp-isolated"])
  expect(h.lease.hasLease("acp-isolated")).toBe(true)
  expect(h.lease.hasLease("acp-contended")).toBe(false)
  expect(readFileSync(lockPath, "utf8")).toBe(foreignRecord)
  await h.turn(history)
  const [promptId, blocks] = proc.prompt.mock.calls[0]
  expect(promptId).toBe("acp-isolated")
  expect(blocks[0]).toMatchObject({ type: "text", text: expect.stringContaining(TEXT_ONLY_HANDOFF_HEADER) })
})

test("turn after a Code Mode reset and warm starts with the history handoff", async () => {
  const h = setup()
  await h.turn([history[0]])
  await h.bridge.setCodeMode(SESSION_ID, false)
  await h.warm()
  expect(h.bridge.getState(SESSION_ID).acpSessionId).toBe("acp-1-1")

  await h.turn(history)
  expect(h.procs).toHaveLength(2)
  const proc = h.procs[1]
  expect(proc.newSession).toHaveBeenCalledTimes(1)
  const [, blocks] = proc.prompt.mock.calls[0]
  const handoff = blocks[0].type === "text" ? blocks[0].text : ""
  expect(handoff).toStartWith(TEXT_ONLY_HANDOFF_HEADER)
  expect(handoff).toContain("Earlier ACP answer")
})

test("an API instruction delta stays pending when entry.list rejects", async () => {
  const h = setup()
  await h.turn([user("Start")])
  const proc = h.procs[0]
  h.listEntries.mockClear()
  h.listEntries
    .mockRejectedValueOnce(new Error("temporary entry.list failure"))
    .mockResolvedValueOnce([{ key: "api/openchamber.lead", value: "Updated lead instructions" }])
  h.bridge.markApiInstructionsDirty(SESSION_ID)

  await h.turn([user("First try")])
  expect(proc.prompt.mock.calls[1][1]).toEqual([{ type: "text", text: "First try" }])
  await h.turn([user("Second try")])
  expect(h.listEntries).toHaveBeenCalledTimes(2)
  expect(proc.prompt.mock.calls[2][1][0]).toMatchObject({
    type: "text", text: expect.stringContaining("Updated lead instructions"),
  })

  h.bridge.markApiInstructionsDirty(SESSION_ID)
  await h.turn([user("Successful empty list")])
  await h.turn([user("No pending update")])
  expect(h.listEntries).toHaveBeenCalledTimes(3)
})

const CHILD_ID = "ses-fork-child"
const CHILD_STORAGE = `antigravity-acp:session:${CHILD_ID}`
const MISSING_SESSION = Object.assign(new Error("Session not found (ACP code -32002)"), { acpCode: -32002 })

async function forkFixture(
  h: ReturnType<typeof setup>,
  options?: { readonly scopedNative?: boolean },
) {
  const parts = await h.turn([history[0]])
  const finish = parts.find((part) => part.type === "finish")
  if (finish?.type !== "finish") throw new Error("missing ACP finish")
  const parentUser = { id: "msg_parent_user", type: "user", text: "Earlier request" }
  const parentAnswer = {
    id: "msg_parent_answer", type: "assistant", model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
    native: options?.scopedNative
      ? finish.providerMetadata
      : finish.providerMetadata?.[ACP_PROVIDER_ID],
  }
  const childUser = { id: "msg_child_user", type: "user", text: "Continue" }
  h.contexts.set(SESSION_ID, [parentUser, parentAnswer, {
    id: "msg_notice", type: "synthetic", metadata: { source: ACP_NOTICE_METADATA_SOURCE },
  }])
  h.contexts.set(CHILD_ID, [parentUser, parentAnswer, childUser])
  h.forks.set(CHILD_ID, { sessionID: SESSION_ID, boundary: { type: "through", messageID: parentAnswer.id } })
  return { parentUser, parentAnswer, childUser }
}

test("native fork waits for the foreground, gives the child its own mode, and sends only new input", async () => {
  const h = setup()
  await forkFixture(h)
  await h.bridge.setMode(SESSION_ID, "plan")
  await h.bridge.setMode(CHILD_ID, "default")
  h.bridge.handleSessionFork(CHILD_ID)
  await h.bridge.warmSession(CHILD_ID)
  await h.turn(history, CHILD_ID)
  const proc = h.procs.find((proc) => proc.forkSession.mock.calls.length > 0)!
  expect(proc.forkSession.mock.calls.map(([input]) => input.sessionId)).toEqual(["acp-0-1"])
  expect(proc.newSession).not.toHaveBeenCalled()
  expect(proc.resumeSession).not.toHaveBeenCalled()
  const id = h.storage.get(CHILD_STORAGE)
  expect(id).toBe(h.bridge.getState(CHILD_ID).acpSessionId)
  expect(id).not.toBe("acp-0-1")
  expect(proc.setMode.mock.calls).toEqual([[id, "default"]])
  expect(proc.prompt.mock.calls).toEqual([[id, [{ type: "text", text: "Continue" }]]])
  expect(h.lease.heldCount).toBe(2)
  expect(h.procs[0].closeSession).not.toHaveBeenCalled()
  h.bridge.handleSessionFork(CHILD_ID)
  await h.turn([user("next")], CHILD_ID)
  expect(proc.forkSession).toHaveBeenCalledTimes(1)
  expect(proc.prompt.mock.calls.at(-1)?.[0]).toBe(id)
})

test("native fork also accepts provider-scoped assistant native metadata", async () => {
  const h = setup()
  await forkFixture(h, { scopedNative: true })
  await h.turn(history, CHILD_ID)
  const proc = h.procs.find((proc) => proc.forkSession.mock.calls.length > 0)
  expect(proc?.forkSession.mock.calls.map(([input]) => input.sessionId)).toEqual(["acp-0-1"])
  expect(proc?.newSession).not.toHaveBeenCalled()
})

test.each(["before", "uncommitted", "child-diverged", "foreign-tail", "desync", "parked"] as const)(
  "uses child text handoff when the native fork source is %s",
  async (reason) => {
    const h = setup()
    const { parentUser, parentAnswer, childUser } = await forkFixture(h)
    switch (reason) {
      case "before":
        h.forks.set(CHILD_ID, {
          sessionID: SESSION_ID,
          boundary: { type: "before", messageID: parentAnswer.id },
        })
        h.contexts.set(CHILD_ID, [parentUser, childUser])
        break
      case "uncommitted":
        h.contexts.set(SESSION_ID, [parentUser, { ...parentAnswer, native: undefined }])
        break
      case "child-diverged":
        h.contexts.set(CHILD_ID, [parentUser, { ...parentAnswer, native: undefined }, childUser])
        break
      case "foreign-tail":
        h.contexts.set(SESSION_ID, [parentUser, parentAnswer, {
          id: "msg_other", type: "assistant", model: { providerID: "other", id: "model" },
        }])
        break
      case "desync":
        h.bridge["sessions"].get(SESSION_ID)!.pendingDesyncReset = true
        break
      case "parked":
        await h.bridge.parkSessionProc(SESSION_ID)
        break
    }
    await h.turn(reason === "before" ? [history[0], history[2]] : history, CHILD_ID)
    const child = h.procs[1]
    expect(child.forkSession).not.toHaveBeenCalled()
    const blocks = child.prompt.mock.calls[0][1]
    const handoff = blocks[0]?.type === "text" ? blocks[0].text : ""
    expect(handoff).toContain(TEXT_ONLY_HANDOFF_HEADER)
    expect(blocks.at(-1)).toEqual({ type: "text", text: "Continue" })
    if (reason === "before") {
      expect(blocks).toHaveLength(2)
      expect(handoff).toContain("[Historical user]: Earlier request")
      expect(JSON.stringify(blocks)).not.toContain("Earlier ACP answer")
    }
  },
)

test("a parent that advances during session/fork invalidates only the candidate", async () => {
  const entered = Promise.withResolvers<void>()
  const finishFork = Promise.withResolvers<{ sessionId: string }>()
  const h = setup(undefined, (proc, sequence) => {
    if (sequence !== 1) return
    proc.forkSession.mockImplementationOnce(() => {
      entered.resolve()
      return finishFork.promise
    })
  })
  await forkFixture(h)
  const childTurn = h.turn(history, CHILD_ID)
  await entered.promise
  await h.turn([user("Parent advanced")])
  finishFork.resolve({ sessionId: "acp-obsolete-fork" })
  await childTurn
  expect(h.procs[1].closeSession.mock.calls).toEqual([["acp-obsolete-fork"]])
  expect(h.procs[0].closeSession).not.toHaveBeenCalled()
  expect(h.lease.hasLease("acp-obsolete-fork")).toBe(false)
  expect(h.storage.get(CHILD_STORAGE)).toBe("acp-1-1")
})

test("a committed native child resumes after restart without requiring a live parent", async () => {
  const first = setup()
  await forkFixture(first)
  await first.turn(history, CHILD_ID)
  const id = String(first.storage.get(CHILD_STORAGE))
  await first.bridge.disposeAll()

  const restarted = setup(undefined, (proc) => {
    proc.resumeSession.mockImplementationOnce(async ({ sessionId }) => ({ sessionId }))
  })
  for (const [key, value] of first.storage) restarted.storage.set(key, value)
  restarted.forks.set(CHILD_ID, first.forks.get(CHILD_ID)!)
  await restarted.turn(history, CHILD_ID)
  const child = restarted.procs[0]
  expect(child.resumeSession.mock.calls.map(([input]) => input.sessionId)).toEqual([id])
  expect(child.newSession).not.toHaveBeenCalled()
  expect(child.forkSession).not.toHaveBeenCalled()
  expect(child.prompt.mock.calls).toEqual([[id, [{ type: "text", text: "Continue" }]]])
})

test("fork failure and an unproven warm mapping start a fresh child without touching the parent", async () => {
  const h = setup(undefined, (proc, sequence) => {
    if (sequence === 1) proc.forkSession.mockRejectedValueOnce(MISSING_SESSION)
  })
  await forkFixture(h)
  h.storage.set(CHILD_STORAGE, "old-empty-warm")
  await h.turn(history, CHILD_ID)
  const child = h.procs[1]
  expect(child.forkSession).toHaveBeenCalledTimes(1)
  expect(child.resumeSession).not.toHaveBeenCalled()
  expect(child.newSession).toHaveBeenCalledTimes(1)
  expect(child.prompt.mock.calls[0][1][0]).toMatchObject({ text: expect.stringContaining(TEXT_ONLY_HANDOFF_HEADER) })
  expect(h.storage.get(CHILD_STORAGE)).toBe("acp-1-1")
  expect(h.procs[0].closeSession).not.toHaveBeenCalled()
})

test.each(["model", "config-model", "thought-level", "mode", "prompt"] as const)(
  "replaces a missing ACP session once after %s and reapplies the active target",
  async (call) => {
    const h = setup()
    await h.turn([history[0]])
    const proc = h.procs[0]
    switch (call) {
      case "model":
        proc.setModel.mockRejectedValueOnce(MISSING_SESSION)
        break
      case "config-model":
        proc.setModel.mockRejectedValueOnce(Object.assign(new Error("unsupported combined model ID"), { acpCode: -32602 }))
        proc.setConfigOption.mockRejectedValueOnce(MISSING_SESSION)
        break
      case "thought-level":
        proc.setModel.mockRejectedValueOnce(Object.assign(new Error("unsupported combined model ID"), { acpCode: -32602 }))
        proc.setConfigOption.mockResolvedValueOnce(undefined).mockRejectedValueOnce(MISSING_SESSION)
        break
      case "mode":
        proc.setMode.mockRejectedValueOnce(MISSING_SESSION)
        await h.bridge.setMode(SESSION_ID, "plan")
        break
      case "prompt":
        proc.prompt.mockRejectedValueOnce(MISSING_SESSION)
        break
    }
    const parts = await h.turn(history, SESSION_ID, "low")
    expect(parts.some((part) => part.type === "error")).toBe(false)
    expect(proc.newSession).toHaveBeenCalledTimes(2)
    expect(proc.resumeSession).not.toHaveBeenCalled()
    expect(proc.setModel.mock.calls.at(-1)).toEqual(["acp-0-2", "gemini-4-neon-low"])
    if (call === "mode") expect(proc.setMode.mock.calls.at(-1)).toEqual(["acp-0-2", "plan"])
    expect(proc.setConfigOption.mock.calls.map(([, option]) => option)).toEqual(
      call === "config-model" ? ["model"] : call === "thought-level" ? ["model", "thought_level"] : [],
    )
    expect(proc.prompt.mock.calls.at(-1)?.[0]).toBe("acp-0-2")
    expect(proc.prompt.mock.calls.at(-1)?.[1][0]).toMatchObject({ text: expect.stringContaining(TEXT_ONLY_HANDOFF_HEADER) })
    expect(h.lease.hasLease("acp-0-1")).toBe(false)
    expect(h.storage.get(STORAGE_KEY)).toBe("acp-0-2")
  },
)

test("model setup and prompt share one recovery and exhausted errors block the outer retry", async () => {
  const h = setup()
  await h.turn([history[0]])
  const proc = h.procs[0]
  proc.setModel.mockRejectedValueOnce(MISSING_SESSION)
  proc.prompt.mockRejectedValueOnce(MISSING_SESSION)
  const part = (await h.turn(history, SESSION_ID, "low")).find((part) => part.type === "error")
  expect(part?.type === "error" && isNonRetryableAcpError(part.error)).toBe(true)
  expect(isNonRetryableAcpError({ data: { message: MISSING_SESSION.message } })).toBe(true)
  expect(isNonRetryableAcpError({ acpCode: -32602, message: "Session not found" })).toBe(false)
  expect(proc.newSession).toHaveBeenCalledTimes(2)
  expect(proc.prompt.mock.calls.map(([id]) => id)).toEqual(["acp-0-1", "acp-0-2"])
  expect(h.storage.has(STORAGE_KEY)).toBe(false)
})

test("a missing session after output does not replay the turn", async () => {
  const h = setup()
  await h.turn([history[0]])
  const proc = h.procs[0]
  proc.prompt.mockImplementationOnce(async (id) => {
    proc.callbacks.onUpdate?.(id, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "partial" } })
    throw MISSING_SESSION
  })
  const parts = await h.turn(history)
  expect(parts.some((part) => part.type === "error")).toBe(true)
  expect(proc.newSession).toHaveBeenCalledTimes(1)
  expect(h.bridge.getState(SESSION_ID).connected).toBe(false)
  await h.turn(history)
  expect(proc.newSession).toHaveBeenCalledTimes(2)
})

test("reset during missing-session recovery prevents replay and clears the replacement mapping", async () => {
  const h = setup()
  await h.turn([history[0]])
  const proc = h.procs[0]
  const entered = Promise.withResolvers<void>()
  const finishReplacement = Promise.withResolvers<{ sessionId: string }>()
  proc.prompt.mockRejectedValueOnce(MISSING_SESSION)
  proc.newSession.mockImplementationOnce(() => {
    entered.resolve()
    return finishReplacement.promise
  })
  const recovering = h.turn(history)
  await entered.promise
  const reset = h.bridge.resetSession(SESSION_ID)
  finishReplacement.resolve({ sessionId: "acp-interrupted-recovery" })
  await reset
  await recovering
  expect(proc.prompt.mock.calls.map(([id]) => id)).toEqual(["acp-0-1", "acp-0-1"])
  expect(h.storage.has(STORAGE_KEY)).toBe(false)
  expect(h.lease.hasLease("acp-interrupted-recovery")).toBe(false)
  await h.turn(history)
  expect(h.procs[1].prompt.mock.calls[0][0]).toBe("acp-1-1")
})

test("a replacement rejected by session/set_mode is never installed or automatically replaced again", async () => {
  const h = setup()
  await h.turn([history[0]])
  const proc = h.procs[0]
  await h.bridge.setMode(SESSION_ID, "plan")
  proc.prompt.mockRejectedValueOnce(MISSING_SESSION)
  proc.setMode.mockRejectedValueOnce(MISSING_SESSION)
  const parts = await h.turn(history)
  expect(parts.some((part) => part.type === "error")).toBe(true)
  expect(proc.newSession).toHaveBeenCalledTimes(2)
  expect(proc.prompt.mock.calls.map(([id]) => id)).toEqual(["acp-0-1", "acp-0-1"])
  expect(h.bridge.getState(SESSION_ID).acpSessionId).toBeNull()
  expect(h.lease.heldCount).toBe(0)
  expect(h.storage.has(STORAGE_KEY)).toBe(false)
})

test("a resumed session rejected by session/set_mode is handed off without resuming it twice", async () => {
  const h = setup(undefined, (proc) => {
    proc.resumeSession.mockResolvedValueOnce({ sessionId: "stored-old" })
    proc.setMode.mockRejectedValueOnce(MISSING_SESSION)
  })
  h.storage.set(STORAGE_KEY, "stored-old")
  await h.bridge.setMode(SESSION_ID, "plan")
  await h.turn(history)
  const proc = h.procs[0]
  expect(proc.resumeSession).toHaveBeenCalledTimes(1)
  expect(proc.setMode.mock.calls).toEqual([["stored-old", "plan"], ["acp-0-1", "plan"]])
  expect(proc.prompt.mock.calls[0][1][0]).toMatchObject({ text: expect.stringContaining(TEXT_ONLY_HANDOFF_HEADER) })
  expect(h.lease.hasLease("stored-old")).toBe(false)
  expect(h.storage.get(STORAGE_KEY)).toBe("acp-0-1")
})
