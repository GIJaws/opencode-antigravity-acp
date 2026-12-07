import { afterEach, describe, expect, test } from "bun:test"
import { Effect } from "effect"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import {
  AcpSessionLeaseManager,
  defaultIsPidAlive,
  sanitizeLeaseFileName,
  type AcpSessionLeaseRecord,
} from "../src/acp-session-lease.js"
import { TEXT_ONLY_HANDOFF_HEADER } from "../src/history-sanitizer.js"
import { SessionBridgeManager, resetSharedCatalogForTests } from "../src/session-bridge.js"

const tempDirs: string[] = []

function makeTempLeaseDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "acp-lease-test-"))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  resetSharedCatalogForTests()
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    try {
      fs.rmSync(dir, { recursive: true, force: true })
    } catch {}
  }
})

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

async function waitFor(predicate: () => boolean, timeoutMs = 1500): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error("waitFor timed out")
    await new Promise((r) => setTimeout(r, 5))
  }
}

function makeMockCtx(initialStorage: Record<string, any> = {}) {
  const store = new Map<string, any>(Object.entries(initialStorage))
  const ctx: any = {
    location: { directory: "/tmp/acp-lease-bridge-test" },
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
      get: () => Effect.succeed({ location: { directory: "/tmp/acp-lease-bridge-test" } }),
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

function makeFakeProc(overrides: {
  readonly onNewSession?: (params: any) => any
  readonly onResumeSession?: (params: any) => any
  readonly onPrompt?: (sid: string, blocks: any[]) => Promise<any>
} = {}) {
  const newSessionCalls: any[] = []
  const resumeSessionCalls: any[] = []
  const promptCalls: Array<{ sid: string; blocks: any[] }> = []
  const closeSessionCalls: string[] = []
  let seq = 0
  const proc: any = {
    isClosed: false,
    disposed: false,
    newSessionCalls,
    resumeSessionCalls,
    promptCalls,
    closeSessionCalls,
    initialize: async () => ({}),
    authenticate: async () => ({}),
    newSession: async (params: any) => {
      newSessionCalls.push(params)
      return overrides.onNewSession?.(params) ?? { sessionId: `acp-fresh-${++seq}` }
    },
    resumeSession: async (params: any) => {
      resumeSessionCalls.push(params)
      if (overrides.onResumeSession) return overrides.onResumeSession(params)
      return { sessionId: params.sessionId }
    },
    setModel: async () => {},
    setConfigOption: async () => {},
    setMode: async () => {},
    prompt: async (sid: string, blocks: any[]) => {
      promptCalls.push({ sid, blocks })
      return overrides.onPrompt?.(sid, blocks) ?? { stopReason: "end_turn" }
    },
    closeSession: async (sid: string) => {
      closeSessionCalls.push(sid)
    },
    cancel: async () => {},
    notifyCancel: () => {},
    killImmediate: () => {
      proc.isClosed = true
    },
    dispose: async () => {
      proc.disposed = true
      proc.isClosed = true
    },
  }
  return proc
}

describe("AcpSessionLeaseManager", () => {
  test("acquires fresh lease with sanitized filename and JSON payload, and releases cleanly", () => {
    const leaseDir = makeTempLeaseDir()
    const mgr = new AcpSessionLeaseManager({
      leaseDir,
      pid: 4242,
      instanceId: "inst-a",
      isPidAlive: () => true,
    })

    const acpId = "5855604c-73e3-43a8-9923-897469d7d382"
    const res = mgr.tryAcquire(acpId, "ses_abc")
    expect(res).toEqual({ acquired: true })
    expect(mgr.hasLease(acpId)).toBe(true)
    expect(mgr.heldCount).toBe(1)

    const lockPath = mgr.lockPathFor(acpId)
    expect(path.dirname(lockPath)).toBe(leaseDir)
    expect(path.basename(lockPath)).toBe(`${acpId}.lock`)
    expect(fs.existsSync(lockPath)).toBe(true)

    const record = JSON.parse(fs.readFileSync(lockPath, "utf8")) as AcpSessionLeaseRecord
    expect(record.pid).toBe(4242)
    expect(record.instanceId).toBe("inst-a")
    expect(record.sessionID).toBe("ses_abc")
    expect(record.acpSessionId).toBe(acpId)
    expect(typeof record.acquiredAt).toBe("number")

    if (process.platform !== "win32") {
      const mode = fs.statSync(lockPath).mode & 0o777
      expect(mode).toBe(0o600)
    }

    mgr.release(acpId)
    expect(fs.existsSync(lockPath)).toBe(false)
    expect(mgr.hasLease(acpId)).toBe(false)
    expect(mgr.heldCount).toBe(0)

    // Idempotent release / releaseAll
    mgr.release(acpId)
    mgr.releaseAll()
  })

  test("sanitizes unsafe characters in acpSessionId to prevent path traversal", () => {
    expect(sanitizeLeaseFileName("../etc/passwd:foo bar")).toBe("___etc_passwd_foo_bar.lock")
    const leaseDir = makeTempLeaseDir()
    const mgr = new AcpSessionLeaseManager({ leaseDir, pid: 1001, instanceId: "inst-s" })
    const trickyId = "../../escape/me"
    expect(mgr.tryAcquire(trickyId, "ses_safe")).toEqual({ acquired: true })
    expect(path.dirname(mgr.lockPathFor(trickyId))).toBe(leaseDir)
    expect(fs.existsSync(mgr.lockPathFor(trickyId))).toBe(true)
    mgr.releaseAll()
    expect(fs.existsSync(mgr.lockPathFor(trickyId))).toBe(false)
  })

  test("allows same-instance re-acquire and refreshes payload", () => {
    const leaseDir = makeTempLeaseDir()
    const mgr = new AcpSessionLeaseManager({
      leaseDir,
      pid: 5150,
      instanceId: "inst-same",
      isPidAlive: () => true,
    })

    expect(mgr.tryAcquire("acp-reacq", "ses_1")).toEqual({ acquired: true })
    expect(mgr.tryAcquire("acp-reacq", "ses_2")).toEqual({ acquired: true })

    const record = JSON.parse(
      fs.readFileSync(mgr.lockPathFor("acp-reacq"), "utf8"),
    ) as AcpSessionLeaseRecord
    expect(record.pid).toBe(5150)
    expect(record.instanceId).toBe("inst-same")
    expect(record.sessionID).toBe("ses_2")

    mgr.releaseAll()
    expect(fs.existsSync(mgr.lockPathFor("acp-reacq"))).toBe(false)
  })

  test("rejects live foreign-PID lock and never overwrites it", () => {
    const leaseDir = makeTempLeaseDir()
    const daemonA = new AcpSessionLeaseManager({
      leaseDir,
      pid: 81858,
      instanceId: "daemon-a",
      isPidAlive: () => true,
    })
    const daemonB = new AcpSessionLeaseManager({
      leaseDir,
      pid: 59801,
      instanceId: "daemon-b",
      isPidAlive: (pid) => pid === 81858 || pid === 59801,
    })

    expect(daemonA.tryAcquire("acp-shared", "ses_owner")).toEqual({ acquired: true })

    const rejected = daemonB.tryAcquire("acp-shared", "ses_challenger")
    expect(rejected).toEqual({
      acquired: false,
      ownerPid: 81858,
      ownerSessionID: "ses_owner",
    })
    expect(daemonB.hasLease("acp-shared")).toBe(false)

    // Lock file remains owned by daemonA
    const record = JSON.parse(
      fs.readFileSync(daemonA.lockPathFor("acp-shared"), "utf8"),
    ) as AcpSessionLeaseRecord
    expect(record.pid).toBe(81858)
    expect(record.instanceId).toBe("daemon-a")

    daemonA.releaseAll()
  })

  test("takes over stale lock owned by a dead PID", () => {
    const leaseDir = makeTempLeaseDir()
    const deadOwner = new AcpSessionLeaseManager({
      leaseDir,
      pid: 77777,
      instanceId: "dead-daemon",
      isPidAlive: () => false,
    })
    expect(deadOwner.tryAcquire("acp-dead", "ses_old")).toEqual({ acquired: true })

    const liveOwner = new AcpSessionLeaseManager({
      leaseDir,
      pid: 88888,
      instanceId: "live-daemon",
      isPidAlive: (pid) => pid === 88888,
    })
    expect(liveOwner.tryAcquire("acp-dead", "ses_new")).toEqual({ acquired: true })

    const record = JSON.parse(
      fs.readFileSync(liveOwner.lockPathFor("acp-dead"), "utf8"),
    ) as AcpSessionLeaseRecord
    expect(record.pid).toBe(88888)
    expect(record.instanceId).toBe("live-daemon")
    expect(record.sessionID).toBe("ses_new")

    liveOwner.releaseAll()
    expect(fs.existsSync(liveOwner.lockPathFor("acp-dead"))).toBe(false)
  })

  test("takes over stale corrupt lock file past staleCorruptMs, while respecting fresh corrupt file", () => {
    const leaseDir = makeTempLeaseDir()
    const mgr = new AcpSessionLeaseManager({
      leaseDir,
      pid: 3333,
      instanceId: "inst-corrupt",
      staleCorruptMs: 5000,
    })

    const lockPath = mgr.lockPathFor("acp-corrupt")
    fs.writeFileSync(lockPath, "{truncated-json", "utf8")

    // Fresh corrupt file (within staleCorruptMs): do not clobber mid-write
    const freshResult = mgr.tryAcquire("acp-corrupt", "ses_c")
    expect(freshResult).toEqual({ acquired: false, ownerPid: 0 })
    expect(fs.readFileSync(lockPath, "utf8")).toBe("{truncated-json")

    // Age mtime beyond staleCorruptMs -> stale corrupt file is unlinked and taken over
    const past = new Date(Date.now() - 10_000)
    fs.utimesSync(lockPath, past, past)

    const staleResult = mgr.tryAcquire("acp-corrupt", "ses_c")
    expect(staleResult).toEqual({ acquired: true })

    const record = JSON.parse(fs.readFileSync(lockPath, "utf8")) as AcpSessionLeaseRecord
    expect(record.pid).toBe(3333)
    expect(record.instanceId).toBe("inst-corrupt")

    mgr.releaseAll()
  })

  test("release never deletes a lock owned by another PID or instance", () => {
    const leaseDir = makeTempLeaseDir()
    const ownerA = new AcpSessionLeaseManager({
      leaseDir,
      pid: 1111,
      instanceId: "inst-1",
      isPidAlive: () => true,
    })
    const ownerB = new AcpSessionLeaseManager({
      leaseDir,
      pid: 2222,
      instanceId: "inst-2",
      isPidAlive: () => true,
    })
    const samePidOtherInstance = new AcpSessionLeaseManager({
      leaseDir,
      pid: 1111,
      instanceId: "inst-other",
      isPidAlive: () => true,
    })

    expect(ownerA.tryAcquire("acp-safe-rel", "ses_a")).toEqual({ acquired: true })
    const lockPath = ownerA.lockPathFor("acp-safe-rel")

    // Foreign PID cannot delete ownerA's lock
    ownerB.release("acp-safe-rel")
    expect(fs.existsSync(lockPath)).toBe(true)

    // Same PID, different instanceId cannot delete ownerA's lock
    samePidOtherInstance.release("acp-safe-rel")
    expect(fs.existsSync(lockPath)).toBe(true)

    // Even if ownerA previously held it, once another owner takes over, ownerA.release must not delete it
    fs.writeFileSync(
      lockPath,
      JSON.stringify({
        pid: 2222,
        instanceId: "inst-2",
        sessionID: "ses_b",
        acpSessionId: "acp-safe-rel",
        acquiredAt: Date.now(),
      }),
      "utf8",
    )
    ownerA.release("acp-safe-rel")
    expect(fs.existsSync(lockPath)).toBe(true)
    const after = JSON.parse(fs.readFileSync(lockPath, "utf8")) as AcpSessionLeaseRecord
    expect(after.pid).toBe(2222)

    ownerB.release("acp-safe-rel")
    expect(fs.existsSync(lockPath)).toBe(false)
  })

  test("fails open on unexpected filesystem errors (e.g. non-directory leaseDir parent)", () => {
    const baseDir = makeTempLeaseDir()
    const blockingFile = path.join(baseDir, "not-a-dir")
    fs.writeFileSync(blockingFile, "x", "utf8")

    const mgr = new AcpSessionLeaseManager({
      leaseDir: path.join(blockingFile, "nested-leases"),
      pid: 4444,
      instanceId: "inst-failopen",
    })

    expect(mgr.tryAcquire("acp-failopen", "ses_fo")).toEqual({ acquired: true })
    expect(() => mgr.release("acp-failopen")).not.toThrow()
    expect(() => mgr.releaseAll()).not.toThrow()
  })

  test("defaultIsPidAlive detects current process and rejects invalid PIDs", () => {
    expect(defaultIsPidAlive(process.pid)).toBe(true)
    expect(defaultIsPidAlive(0)).toBe(false)
    expect(defaultIsPidAlive(-5)).toBe(false)
    expect(defaultIsPidAlive(1.5)).toBe(false)
  })
})

describe("SessionBridgeManager cross-process lease integration", () => {
  test("skips resumeSession when live foreign PID holds storedId, arms pendingFreshHandoff, leases newSession, and cleans up on disposeAll", async () => {
    const leaseDir = makeTempLeaseDir()
    const SESSION_ID = "ses-dual-daemon"
    const STORED_ACP_ID = "5855604c-73e3-43a8-9923-897469d7d382"

    // Daemon A (live foreign PID) already owns STORED_ACP_ID
    const daemonALease = new AcpSessionLeaseManager({
      leaseDir,
      pid: 81858,
      instanceId: "daemon-a",
      isPidAlive: () => true,
    })
    expect(daemonALease.tryAcquire(STORED_ACP_ID, SESSION_ID)).toEqual({ acquired: true })

    // Daemon B boots with same persisted storage pointing to STORED_ACP_ID
    const daemonBLease = new AcpSessionLeaseManager({
      leaseDir,
      pid: 59801,
      instanceId: "daemon-b",
      isPidAlive: (pid) => pid === 81858 || pid === 59801,
    })
    const { ctx } = makeMockCtx({
      [`antigravity-acp:session:${SESSION_ID}`]: STORED_ACP_ID,
    })
    const fakeProc = makeFakeProc({
      onNewSession: () => ({ sessionId: "acp-isolated-new-1" }),
    })

    const exitListenersBefore = process.listenerCount("exit")
    const origWarn = console.warn
    const warnings: string[] = []
    console.warn = (...args: unknown[]) => {
      warnings.push(args.map(String).join(" "))
    }

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-lease-bridge-test", undefined, {
      createProc: () => fakeProc,
      sessionLease: daemonBLease,
    })
    expect(process.listenerCount("exit")).toBe(exitListenersBefore + 1)

    try {
      // 1. Warm path: verify conflict skips resumeSession, installs fresh isolated session,
      //    arms pendingFreshHandoff, records lastError warning, and leases new ID.
      await bridge.warmSession(SESSION_ID)
      await waitFor(() => bridge.getState(SESSION_ID).connected)

      expect(fakeProc.resumeSessionCalls).toHaveLength(0)
      expect(fakeProc.newSessionCalls).toHaveLength(1)

      const state = bridge.getState(SESSION_ID)
      expect(state.acpSessionId).toBe("acp-isolated-new-1")
      expect(state.lastError).toContain("PID 81858")
      expect(state.lastError).toContain(STORED_ACP_ID)
      expect((bridge as any).getOrCreateSession(SESSION_ID).pendingFreshHandoff).toBe(true)
      expect(warnings.some((w) => w.includes("PID 81858") && w.includes(STORED_ACP_ID))).toBe(true)

      // Daemon B holds lease on the new isolated session; Daemon A's foreign lock is untouched.
      expect(daemonBLease.hasLease("acp-isolated-new-1")).toBe(true)
      expect(fs.existsSync(daemonBLease.lockPathFor("acp-isolated-new-1"))).toBe(true)
      expect(fs.existsSync(daemonALease.lockPathFor(STORED_ACP_ID))).toBe(true)
      const foreignLock = JSON.parse(
        fs.readFileSync(daemonALease.lockPathFor(STORED_ACP_ID), "utf8"),
      ) as AcpSessionLeaseRecord
      expect(foreignLock.pid).toBe(81858)

      // 2. First real turn consumes pendingFreshHandoff -> sends plain-text handoff on new isolated session
      const lm = bridge.createLanguageModel("gemini-4-neon")
      const prompt = [
        { role: "user", content: [{ type: "text", text: "Earlier task context" }] },
        {
          role: "assistant",
          content: [{ type: "text", text: "Earlier ACP progress" }],
          providerOptions: { "antigravity-acp": { acp: true } },
        },
        { role: "user", content: [{ type: "text", text: "Continue safely" }] },
      ] as any
      const res = await lm.doStream({
        prompt,
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": SESSION_ID },
      } as any)
      const parts = await readAllParts(res.stream)
      expect(parts.find((p) => p.type === "finish")?.finishReason?.unified).toBe("stop")

      expect(fakeProc.resumeSessionCalls).toHaveLength(0)
      expect(fakeProc.promptCalls).toHaveLength(1)
      expect(fakeProc.promptCalls[0].sid).toBe("acp-isolated-new-1")
      const promptText = fakeProc.promptCalls[0].blocks
        .filter((b: any) => b.type === "text")
        .map((b: any) => b.text)
        .join("\n")
      expect(promptText).toContain(TEXT_ONLY_HANDOFF_HEADER)
      expect(promptText).toContain("Earlier ACP progress")
      expect(promptText).toContain("Continue safely")
    } finally {
      console.warn = origWarn
      await bridge.disposeAll()
    }

    // disposeAll releases Daemon B's lease, removes the exit listener, and leaves Daemon A's foreign lock intact
    expect(daemonBLease.heldCount).toBe(0)
    expect(fs.existsSync(daemonBLease.lockPathFor("acp-isolated-new-1"))).toBe(false)
    expect(fs.existsSync(daemonALease.lockPathFor(STORED_ACP_ID))).toBe(true)
    expect(process.listenerCount("exit")).toBe(exitListenersBefore)

    daemonALease.releaseAll()
  })

  test("releases leases across softResetForHandoff, resetSession, resume failure, and LRU eviction", async () => {
    const leaseDir = makeTempLeaseDir()
    const lease = new AcpSessionLeaseManager({
      leaseDir,
      pid: 60001,
      instanceId: "daemon-lifecycle",
      isPidAlive: (pid) => pid === 60001,
    })
    const { ctx } = makeMockCtx({
      "antigravity-acp:session:ses-fail-resume": "acp-unresumable",
    })
    let procSeq = 0
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-lease-bridge-test", undefined, {
      createProc: () => {
        const idx = ++procSeq
        return makeFakeProc({
          onNewSession: () => ({ sessionId: `acp-lc-${idx}-${Math.random().toString(36).slice(2, 6)}` }),
          onResumeSession: async (params) => {
            if (params.sessionId === "acp-unresumable") {
              throw new Error("expired on server")
            }
            return { sessionId: params.sessionId }
          },
        })
      },
      sessionLease: lease,
    })

    try {
      // 1. Failed resume releases lease on storedId and acquires lease on newSession ID
      await bridge.warmSession("ses-fail-resume")
      await waitFor(() => bridge.getState("ses-fail-resume").connected)
      const firstId = bridge.getState("ses-fail-resume").acpSessionId!
      expect(firstId).not.toBe("acp-unresumable")
      expect(fs.existsSync(lease.lockPathFor("acp-unresumable"))).toBe(false)
      expect(fs.existsSync(lease.lockPathFor(firstId))).toBe(true)

      // 2. softResetForHandoff releases the old lease while keeping the live proc
      await bridge.softResetForHandoff("ses-fail-resume")
      expect(fs.existsSync(lease.lockPathFor(firstId))).toBe(false)

      // 3. Next turn on the kept proc acquires a fresh lease, and resetSession releases it
      const lm = bridge.createLanguageModel("gemini-4-neon")
      const turnRes = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Hello after soft reset" }] }],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-fail-resume" },
      } as any)
      await readAllParts(turnRes.stream)
      const secondId = bridge.getState("ses-fail-resume").acpSessionId!
      expect(secondId).not.toBe(firstId)
      expect(fs.existsSync(lease.lockPathFor(secondId))).toBe(true)
      await bridge.resetSession("ses-fail-resume")
      expect(fs.existsSync(lease.lockPathFor(secondId))).toBe(false)

      // 4. Idle LRU eviction (MAX_IDLE_WARMED_SESSIONS = 2): warming 3 sessions evicts the oldest
      //    and releases the evicted session's lease while keeping the newer 2 leased.
      await bridge.warmSession("ses-lru-1")
      await waitFor(() => bridge.getState("ses-lru-1").connected)
      const lru1Id = bridge.getState("ses-lru-1").acpSessionId!
      expect(fs.existsSync(lease.lockPathFor(lru1Id))).toBe(true)

      await bridge.warmSession("ses-lru-2")
      await waitFor(() => bridge.getState("ses-lru-2").connected)
      const lru2Id = bridge.getState("ses-lru-2").acpSessionId!

      await bridge.warmSession("ses-lru-3")
      await waitFor(() => bridge.getState("ses-lru-3").connected)
      const lru3Id = bridge.getState("ses-lru-3").acpSessionId!

      await waitFor(() => !bridge.getState("ses-lru-1").connected)
      expect(fs.existsSync(lease.lockPathFor(lru1Id))).toBe(false)
      expect(fs.existsSync(lease.lockPathFor(lru2Id))).toBe(true)
      expect(fs.existsSync(lease.lockPathFor(lru3Id))).toBe(true)
    } finally {
      await bridge.disposeAll()
    }

    expect(lease.heldCount).toBe(0)
  })
})
