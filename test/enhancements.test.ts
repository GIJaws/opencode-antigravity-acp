import { afterEach, describe, expect, test } from "bun:test"
import { Effect, Scope } from "effect"
import http from "node:http"
import path from "node:path"
import {
  buildAgySpawnArgs,
  type AcpProcessOptions,
  type AcpSessionUpdate,
} from "../src/acp-client.js"
import {
  normalizeExtraDirs,
  parseAcpMode,
  parseMcpPassthroughMode,
  resolvePluginConfig,
  toAcpMcpServer,
} from "../src/config.js"
import {
  normalizeMcpServerName,
  normalizeMcpUrl,
  normalizeStdioSignature,
  type AgyMcpServerDescriptor,
} from "../src/agy-mcp-discovery.js"
import {
  ACP_PROVIDER_ID,
  TEXT_ONLY_HANDOFF_HEADER,
  buildLocalCompactionSummary,
  isNonRetryableAcpError,
} from "../src/history-sanitizer.js"
import pluginDef, {
  ACP_NOTICE_METADATA_SOURCE,
  formatMcpStatusNotice,
  formatMcpStatusSummary,
  setModelDiscovererForTests,
} from "../src/index.js"
import {
  SessionBridgeManager,
  extractAdvertisedModes,
  enrichMcpToolDescription,
  resetSharedCatalogForTests,
} from "../src/session-bridge.js"

afterEach(() => {
  setModelDiscovererForTests(undefined)
  resetSharedCatalogForTests()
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

function makeMockCtx(
  initialStorage: Record<string, any> = {},
  extra: {
    readonly options?: Record<string, unknown>
    readonly worktrees?: readonly string[]
  } = {},
) {
  const store = new Map<string, any>(Object.entries(initialStorage))
  const hooks = new Map<string, Array<(input: any) => Effect.Effect<void>>>()
  const commands = new Map<string, { name: string; description?: string; execute: (input: any) => Effect.Effect<void, unknown> }>()
  const notices: Array<{
    sessionID: string
    text: string
    description?: string
    metadata?: Record<string, unknown>
    resume?: boolean
  }> = []
  let providerReloadCount = 0
  let mcpEntries: Array<[string, any]> = []
  let mcpTransformCb: ((editor: any) => void) | undefined

  const ctx: any = {
    location: { directory: "/tmp/acp-enhancements-test" },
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
      get: () => Effect.succeed({ location: { directory: "/tmp/acp-enhancements-test" } }),
      update: () => Effect.void,
      synthetic: (input: any) =>
        Effect.sync(() => {
          notices.push(input)
          return {}
        }),
      hook: (name: string, cb: (input: any) => Effect.Effect<void>) =>
        Effect.sync(() => {
          const list = hooks.get(name) ?? []
          list.push(cb)
          hooks.set(name, list)
          return { dispose: Effect.void }
        }),
    },
    permission: {
      assert: () => Effect.void,
    },
    provider: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
      reload: () =>
        Effect.sync(() => {
          providerReloadCount += 1
        }),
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
      transform: (cb: (editor: any) => void) =>
        Effect.sync(() => {
          mcpTransformCb = cb
          cb({ list: () => mcpEntries })
          return { dispose: Effect.void }
        }),
    },
    command: {
      transform: (cb: (editor: any) => void) =>
        Effect.sync(() => {
          cb({
            add: (def: any) => {
              commands.set(def.name, def)
            },
          })
          return { dispose: Effect.void }
        }),
    },
    worktree: extra.worktrees
      ? {
          list: () =>
            Effect.succeed({
              data: extra.worktrees!.map((dir) => ({ directory: dir })),
            }),
        }
      : undefined,
  }

  return {
    ctx,
    store,
    hooks,
    commands,
    notices,
    getProviderReloadCount: () => providerReloadCount,
    setMcps(entries: Array<[string, any]>) {
      mcpEntries = entries
      mcpTransformCb?.({ list: () => mcpEntries })
    },
  }
}

function makeFakeProc(overrides: {
  readonly onSetMode?: (sid: string, mode: string) => void
  readonly onNewSession?: (params: any) => any
  readonly onResumeSession?: (params: any) => any
  readonly onPrompt?: (sid: string, blocks: any[]) => Promise<any>
} = {}) {
  const setModeCalls: Array<{ sid: string; mode: string }> = []
  const newSessionCalls: any[] = []
  const resumeSessionCalls: any[] = []
  const promptCalls: Array<{ sid: string; blocks: any[] }> = []
  let seq = 0
  const proc: any = {
    isClosed: false,
    disposed: false,
    setModeCalls,
    newSessionCalls,
    resumeSessionCalls,
    promptCalls,
    initialize: async () => ({}),
    authenticate: async () => ({}),
    newSession: async (params: any) => {
      newSessionCalls.push(params)
      return overrides.onNewSession?.(params) ?? { sessionId: `acp-sess-${++seq}` }
    },
    resumeSession: async (params: any) => {
      resumeSessionCalls.push(params)
      if (overrides.onResumeSession) return overrides.onResumeSession(params)
      return { sessionId: params.sessionId }
    },
    setModel: async () => {},
    setConfigOption: async () => {},
    setMode: async (sid: string, mode: string) => {
      setModeCalls.push({ sid, mode })
      overrides.onSetMode?.(sid, mode)
    },
    prompt: async (sid: string, blocks: any[]) => {
      promptCalls.push({ sid, blocks })
      return overrides.onPrompt?.(sid, blocks) ?? { stopReason: "end_turn" }
    },
    closeSession: async () => {},
    cancel: async () => {},
    notifyCancel: () => {},
    dispose: async () => {
      proc.disposed = true
      proc.isClosed = true
    },
  }
  return proc
}

describe("Plugin config, spawn args, and MCP conversion", () => {
  test("resolvePluginConfig keeps turbo and sandbox off by default and honors env precedence", () => {
    expect(resolvePluginConfig(undefined, {})).toEqual({
      turbo: false,
      sandbox: false,
      extraDirs: [],
      passthroughMcpServers: [],
      mcpPassthroughMode: "manual",
      defaultMode: "auto",
      steerEnabled: true,
      contextLimits: {},
      outputLimits: {},
    })

    const fromOptions = resolvePluginConfig(
      {
        turbo: true,
        sandbox: true,
        extraDirs: ["/repo/a", "/repo/b"],
        passthroughMcpServers: ["context7", "github"],
      },
      {},
    )
    expect(fromOptions).toEqual({
      turbo: true,
      sandbox: true,
      extraDirs: ["/repo/a", "/repo/b"],
      passthroughMcpServers: ["context7", "github"],
      mcpPassthroughMode: "manual",
      defaultMode: "turbo",
      steerEnabled: true,
      contextLimits: {},
      outputLimits: {},
    })

    const envOverride = resolvePluginConfig(
      { turbo: true, sandbox: true, mcpPassthroughMode: "all" },
      {
        ANTIGRAVITY_ACP_TURBO: "0",
        ANTIGRAVITY_ACP_SANDBOX: "off",
        ANTIGRAVITY_ACP_ADD_DIRS: `/x${path.delimiter}/y`,
        ANTIGRAVITY_ACP_MCP_SERVERS: "linear, context7",
        ANTIGRAVITY_ACP_MCP_MODE: "non-duplicate",
      },
    )
    expect(envOverride).toEqual({
      turbo: false,
      sandbox: false,
      extraDirs: ["/x", "/y"],
      passthroughMcpServers: ["linear", "context7"],
      mcpPassthroughMode: "dedup",
      defaultMode: "auto",
      steerEnabled: true,
      contextLimits: {},
      outputLimits: {},
    })
  })

  test("parseMcpPassthroughMode and resolvePluginConfig support friendly aliases and shorthands", () => {
    expect(parseMcpPassthroughMode("off")).toBe("off")
    expect(parseMcpPassthroughMode("none")).toBe("off")
    expect(parseMcpPassthroughMode("manual")).toBe("manual")
    expect(parseMcpPassthroughMode("selected")).toBe("manual")
    expect(parseMcpPassthroughMode("dedup")).toBe("dedup")
    expect(parseMcpPassthroughMode("non-duplicate")).toBe("dedup")
    expect(parseMcpPassthroughMode("unique")).toBe("dedup")
    expect(parseMcpPassthroughMode("auto")).toBe("dedup")
    expect(parseMcpPassthroughMode("all")).toBe("all")
    expect(parseMcpPassthroughMode("*")).toBe("all")
    expect(parseMcpPassthroughMode("bogus")).toBeUndefined()

    expect(resolvePluginConfig({ mcpMode: "unique" }, {}).mcpPassthroughMode).toBe("dedup")
    expect(resolvePluginConfig({ passthroughMcpServers: ["*"] }, {})).toMatchObject({
      mcpPassthroughMode: "all",
      passthroughMcpServers: [],
    })
    expect(resolvePluginConfig({}, { ANTIGRAVITY_ACP_MCP_SERVERS: "non-duplicate" })).toMatchObject({
      mcpPassthroughMode: "dedup",
      passthroughMcpServers: [],
    })
    expect(
      resolvePluginConfig(
        { passthroughMcpServers: ["all"] },
        { ANTIGRAVITY_ACP_MCP_MODE: "off" },
      ),
    ).toMatchObject({
      mcpPassthroughMode: "off",
      passthroughMcpServers: [],
    })
  })

  test("buildAgySpawnArgs includes --sandbox and --dangerously-skip-permissions only when requested", () => {
    expect(buildAgySpawnArgs()).toEqual([
      "acp",
      "--stdio",
      "--process-per-session",
      "--disable-telemetry",
    ])
    expect(buildAgySpawnArgs({ sandbox: true })).toEqual([
      "acp",
      "--stdio",
      "--process-per-session",
      "--disable-telemetry",
      "--sandbox",
    ])
    expect(
      buildAgySpawnArgs({
        dangerouslySkipPermissions: true,
        sandbox: false,
        extraDirs: ["/extra/one", "/extra/two"],
      }),
    ).toEqual([
      "acp",
      "--stdio",
      "--process-per-session",
      "--disable-telemetry",
      "--dangerously-skip-permissions",
      "--add-dir",
      "/extra/one",
      "--add-dir",
      "/extra/two",
    ])
  })

  test("parseAcpMode and normalizeExtraDirs handle aliases and deduplication", () => {
    expect(parseAcpMode("turbo")).toBe("turbo")
    expect(parseAcpMode("YOLO")).toBe("turbo")
    expect(parseAcpMode("accept_edits")).toBe("accept-edits")
    expect(parseAcpMode("ask")).toBe("default")
    expect(parseAcpMode("")).toBe("default")
    expect(parseAcpMode("plan")).toBe("plan")
    expect(parseAcpMode("unknown")).toBeUndefined()

    expect(
      normalizeExtraDirs(["/repo/main", "/repo/extra", "/repo/extra/", "../sibling"], "/repo/main"),
    ).toEqual([path.resolve("/repo/extra"), path.resolve("/repo/sibling")])
  })

  test("toAcpMcpServer converts local stdio and remote HTTP OpenCode MCP configs", () => {
    expect(
      toAcpMcpServer("context7", {
        type: "remote",
        url: "https://mcp.context7.com/mcp",
        headers: { Authorization: "Bearer secret" },
      }),
    ).toEqual({
      type: "http",
      name: "context7",
      url: "https://mcp.context7.com/mcp",
      headers: [{ name: "Authorization", value: "Bearer secret" }],
    })

    expect(
      toAcpMcpServer("fs", {
        type: "local",
        command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
        environment: { LOG_LEVEL: "warn" },
      }),
    ).toEqual({
      name: "fs",
      command: "npx",
      args: ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
      env: [{ name: "LOG_LEVEL", value: "warn" }],
    })

    expect(toAcpMcpServer("off", { type: "remote", url: "https://x.test", disabled: true })).toBeUndefined()
    expect(toAcpMcpServer("empty", { type: "local", command: [] })).toBeUndefined()
  })
})

describe("Turbo mode, sandbox, --add-dir, and current_mode_update", () => {
  test("turbo config launches with --dangerously-skip-permissions, keeps sandbox off, and avoids setMode('auto')", async () => {
    const spawnOpts: AcpProcessOptions[] = []
    const procs: any[] = []
    const { ctx } = makeMockCtx({}, { worktrees: ["/tmp/wt-1", "/tmp/acp-enhancements-test"] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig({
        turbo: true,
        extraDirs: ["/tmp/extra-lib"],
      }, {}),
      createProc: (opts) => {
        spawnOpts.push(opts)
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-turbo" },
            prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
          } as any)
        ).stream,
      )

      expect(spawnOpts).toHaveLength(1)
      expect(spawnOpts[0].dangerouslySkipPermissions).toBe(true)
      expect(spawnOpts[0].sandbox).toBe(false)
      expect(spawnOpts[0].extraDirs).toEqual([
        path.resolve("/tmp/extra-lib"),
        path.resolve("/tmp/wt-1"),
      ])
      // Must send "default" rather than "auto" so agy does not auto-enable terminal sandbox.
      expect(procs[0].setModeCalls).toEqual([{ sid: "acp-sess-1", mode: "default" }])
      expect(bridge.getState("ses-turbo").mode).toBe("turbo")
      expect(bridge.getState("ses-turbo").sandboxEnabled).toBe(false)

      // Even Turbo cannot approve requests after the owning turn has finished.
      const outcome = await spawnOpts[0].onPermissionRequest!({
        sessionId: "acp-sess-1",
        toolCall: { toolCallId: "late", name: "run_command", kind: "execute" },
        options: [{ optionId: "allow-once", kind: "allow_once" }],
      })
      expect(outcome).toEqual({ outcome: "cancelled" })
    } finally {
      await bridge.disposeAll()
    }
  })

  test("switching into and out of turbo mode respawns with updated flag and hands off history", async () => {
    const spawnOpts: AcpProcessOptions[] = []
    const procs: any[] = []
    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      createProc: (opts) => {
        spawnOpts.push(opts)
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      const lm = bridge.createLanguageModel("gemini-4-neon")
      const headers = { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-switch-turbo" }
      const turn1Prompt = [{ role: "user", content: [{ type: "text", text: "first message" }] }]
      await readAllParts((await lm.doStream({ headers, prompt: turn1Prompt } as any)).stream)
      expect(spawnOpts[0].dangerouslySkipPermissions).toBe(false)

      await bridge.setMode("ses-switch-turbo", "turbo")
      expect(procs[0].disposed).toBe(true)

      const turn2Prompt = [
        ...turn1Prompt,
        {
          role: "assistant",
          content: [{ type: "text", text: "first answer" }],
          providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
        },
        { role: "user", content: [{ type: "text", text: "second message" }] },
      ]
      await readAllParts((await lm.doStream({ headers, prompt: turn2Prompt } as any)).stream)

      expect(spawnOpts).toHaveLength(2)
      expect(spawnOpts[1].dangerouslySkipPermissions).toBe(true)
      expect(procs[1].promptCalls[0].blocks[0].text).toContain(TEXT_ONLY_HANDOFF_HEADER)
      expect(procs[1].promptCalls[0].blocks[0].text).toContain("first message")
    } finally {
      await bridge.disposeAll()
    }
  })

  test("current_mode_update syncs mode back to session state while preserving turbo baseline", async () => {
    const callbacks: Array<(sid: string, update: AcpSessionUpdate) => void> = []
    const changed: string[] = []
    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(
      ctx,
      "/tmp/acp-enhancements-test",
      (sid) => changed.push(sid),
      {
        pluginConfig: resolvePluginConfig({ turbo: true }, {}),
        createProc: (opts) => {
          callbacks.push(opts.onUpdate!)
          return makeFakeProc()
        },
      },
    )

    try {
      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-mode-sync" },
            prompt: [{ role: "user", content: [{ type: "text", text: "hello" }] }],
          } as any)
        ).stream,
      )
      expect(bridge.getState("ses-mode-sync").mode).toBe("turbo")

      // agy echoing baseline "default" while in turbo must not clobber turbo.
      callbacks[0]("acp-sess-1", { sessionUpdate: "current_mode_update", currentModeId: "default" })
      expect(bridge.getState("ses-mode-sync").mode).toBe("turbo")

      // Switching to "plan" updates mode and notifies listeners.
      callbacks[0]("acp-sess-1", { sessionUpdate: "current_mode_update", currentModeId: "plan" })
      expect(bridge.getState("ses-mode-sync").mode).toBe("plan")
      expect(changed).toContain("ses-mode-sync")

      // Switching to "accept-edits" syncs cleanly too.
      callbacks[0]("acp-sess-1", { sessionUpdate: "current_mode_update", modeId: "accept_edits" })
      expect(bridge.getState("ses-mode-sync").mode).toBe("accept-edits")
    } finally {
      await bridge.disposeAll()
    }
  })

  test("leaving turbo after current_mode_update('plan') still respawns without --dangerously-skip-permissions", async () => {
    const callbacks: Array<(sid: string, update: AcpSessionUpdate) => void> = []
    const spawnOpts: AcpProcessOptions[] = []
    const procs: any[] = []
    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig({ turbo: true }, {}),
      createProc: (opts) => {
        spawnOpts.push(opts)
        callbacks.push(opts.onUpdate!)
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      const lm = bridge.createLanguageModel("gemini-4-neon")
      const headers = { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-turbo-plan-exit" }
      await readAllParts(
        (
          await lm.doStream({
            headers,
            prompt: [{ role: "user", content: [{ type: "text", text: "turn 1" }] }],
          } as any)
        ).stream,
      )
      expect(spawnOpts[0].dangerouslySkipPermissions).toBe(true)

      // agy switches to plan mode mid-session while still running the turbo proc.
      callbacks[0]("acp-sess-1", { sessionUpdate: "current_mode_update", currentModeId: "plan" })
      expect(bridge.getState("ses-turbo-plan-exit").mode).toBe("plan")

      // User explicitly switches to Ask (default): must dispose turbo proc and respawn safely.
      await bridge.setMode("ses-turbo-plan-exit", "default")
      expect(procs[0].disposed).toBe(true)

      await readAllParts(
        (
          await lm.doStream({
            headers,
            prompt: [{ role: "user", content: [{ type: "text", text: "turn 2" }] }],
          } as any)
        ).stream,
      )
      expect(spawnOpts).toHaveLength(2)
      expect(spawnOpts[1].dangerouslySkipPermissions).toBe(false)
    } finally {
      await bridge.disposeAll()
    }
  })
})

describe("Custom MCP passthrough and lifecycle hooks", () => {
  test("selectively forwards enabled OpenCode MCP servers to agy acp and persists allowlist", async () => {
    const procs: any[] = []
    const { ctx, store } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateAvailableMcpServers([
        ["context7", { type: "remote", url: "https://mcp.context7.com/mcp" }],
        ["localfs", { type: "local", command: ["mcp-fs", "--ro"] }],
        ["disabledSrv", { type: "remote", url: "https://off.test", disabled: true }],
      ])

      const stateAfterEnable = await bridge.setPassthroughMcp("ses-mcp", "context7", true)
      expect(stateAfterEnable.mcpPassthroughMode).toBe("manual")
      expect(stateAfterEnable.passthroughMcpServers).toEqual(["context7"])
      expect(stateAfterEnable.availableMcpServers).toEqual([
        { name: "context7", type: "remote", disabled: false, enabled: true },
        { name: "disabledSrv", type: "remote", disabled: true, enabled: false },
        { name: "localfs", type: "local", disabled: false, enabled: false },
      ])
      expect(store.get("antigravity-acp:passthrough-mcp:v2")).toEqual({
        mode: "manual",
        servers: ["context7"],
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-mcp" },
            prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
          } as any)
        ).stream,
      )

      const firstMcps = procs[0].newSessionCalls[0].mcpServers
      expect(firstMcps.map((m: any) => m.name)).toEqual(["oc", "context7"])
      expect(firstMcps[1]).toEqual({
        type: "http",
        name: "context7",
        url: expect.stringMatching(/^http:\/\/127\.0\.0\.1:\d+\/proxy\/context7$/),
        headers: bridge.mcpRelay.authHeaders(),
      })
      expect(bridge.mcpRelay.getHttpProxyTarget("context7")).toEqual({
        url: "https://mcp.context7.com/mcp",
      })

      // Enabling a second stdio MCP refreshes the ACP session on the same proc.
      await bridge.setPassthroughMcp("ses-mcp", "localfs", true)
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-mcp" },
            prompt: [
              { role: "user", content: [{ type: "text", text: "hi" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "reply" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "next" }] },
            ],
          } as any)
        ).stream,
      )

      // Same live proc reused via softResetForHandoff; new session has oc + context7 + localfs.
      expect(procs).toHaveLength(1)
      const secondMcps = procs[0].newSessionCalls[1].mcpServers
      expect(secondMcps.map((m: any) => m.name)).toEqual(["oc", "context7", "localfs"])
      expect(secondMcps[2]).toEqual({
        name: "localfs",
        command: "mcp-fs",
        args: ["--ro"],
        env: [],
      })
    } finally {
      await bridge.disposeAll()
    }
  })

  test("compaction summary and non-retryable error detection behave cleanly", () => {
    const summary = buildLocalCompactionSummary([
      { role: "user", content: [{ type: "text", text: "Refactor auth module" }] },
      {
        role: "assistant",
        content: [{ type: "text", text: "Antigravity ACP cooldown active" }],
        providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } },
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "Updated auth.ts and added tests." }],
      },
    ])
    expect(summary).toContain("Refactor auth module")
    expect(summary).toContain("Updated auth.ts and added tests.")
    expect(summary).not.toContain("cooldown active")

    expect(isNonRetryableAcpError(new Error("RESOURCE_EXHAUSTED: quota exceeded"))).toBe(true)
    expect(isNonRetryableAcpError({ statusCode: 429, message: "Too Many Requests" })).toBe(true)
    expect(isNonRetryableAcpError({ name: "AgyNotFoundError", message: "missing" })).toBe(true)
    expect(isNonRetryableAcpError(new Error("transient socket reset"))).toBe(false)
  })

  test("index.ts registers compaction, retry, fork hooks and /agy-mode, /agy-codemode, /agy-mcp commands", async () => {
    const mock = makeMockCtx()
    const scope = Effect.runSync(Scope.make())
    try {
      await Effect.runPromise(pluginDef.effect(mock.ctx).pipe(Scope.provide(scope)))

      mock.setMcps([["context7", { type: "remote", url: "https://mcp.context7.com/mcp" }]])

      // Compaction hook produces a deterministic local summary without calling ACP.
      const compactionInput: any = {
        sessionID: "ses-hook-1",
        model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
        messages: [{ role: "user", content: [{ type: "text", text: "Hello compaction" }] }],
      }
      for (const cb of mock.hooks.get("compaction") ?? []) {
        await Effect.runPromise(cb(compactionInput))
      }
      expect(compactionInput.result?.summary).toContain("Hello compaction")

      // Retry hook blocks retries on 429 / quota errors.
      const retryInput: any = {
        sessionID: "ses-hook-1",
        model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
        error: new Error("API error (attempt 1): RESOURCE_EXHAUSTED (code 429)"),
        attempt: 1,
        decision: { retry: true, delay: 1000 },
      }
      for (const cb of mock.hooks.get("retry") ?? []) {
        await Effect.runPromise(cb(retryInput))
      }
      expect(retryInput.decision).toEqual({ retry: false })

      // Fork hook executes cleanly without throwing.
      for (const cb of mock.hooks.get("fork") ?? []) {
        await Effect.runPromise(cb({ sessionID: "ses-forked" }))
      }

      // Server-side slash commands work across OpenChamber, TUI, and Desktop.
      expect([...mock.commands.keys()].sort()).toEqual([
        "agy-codemode",
        "agy-mcp",
        "agy-mode",
        "agy-reload",
        "agy-reset",
        "agy-usage",
      ])

      const assertValidNotice = (notice: (typeof mock.notices)[number] | undefined) => {
        expect(notice).toBeDefined()
        expect(notice?.resume).toBe(false)
        expect(notice?.description?.trim().length).toBeGreaterThan(0)
        expect(notice?.description).not.toContain("\n")
        expect(notice?.metadata).toEqual({ source: ACP_NOTICE_METADATA_SOURCE })
      }

      // /agy-mode status + set + invalid
      await Effect.runPromise(
        mock.commands.get("agy-mode")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-mode" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain("Antigravity ACP mode:")

      await Effect.runPromise(
        mock.commands.get("agy-mode")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-mode invalid-mode" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain('Unknown Antigravity mode "invalid-mode"')

      await Effect.runPromise(
        mock.commands.get("agy-mode")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-mode turbo" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.text).toContain('mode set to "turbo"')
      expect(mock.notices.at(-1)?.description).toContain('mode set to "turbo"')

      // /agy-mcp list + toggle + dedup + mode all + off + clear
      await Effect.runPromise(
        mock.commands.get("agy-mcp")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-mcp" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain("Antigravity MCP passthrough:")

      await Effect.runPromise(
        mock.commands.get("agy-mcp")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "toggle context7" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.text).toContain('Direct MCP passthrough for "context7": ON')
      expect(mock.notices.at(-1)?.text).toContain("context7 (remote): DIRECT ON")
      expect(mock.notices.at(-1)?.description).toContain('Direct MCP passthrough for "context7": ON')

      await Effect.runPromise(
        mock.commands.get("agy-mcp")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "dedup" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.text).toContain('Direct MCP passthrough mode set to "dedup"')
      expect(mock.notices.at(-1)?.text).toContain("mode: dedup")
      expect(mock.notices.at(-1)?.description).toContain('Direct MCP passthrough mode set to "dedup"')
      expect(mock.notices.at(-1)?.description).toContain("direct: context7")

      await Effect.runPromise(
        mock.commands.get("agy-mcp")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "mode all" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.text).toContain('Direct MCP passthrough mode set to "all"')
      expect(mock.notices.at(-1)?.description).toContain('Direct MCP passthrough mode set to "all"')

      await Effect.runPromise(
        mock.commands.get("agy-mcp")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "off" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.text).toContain('Direct MCP passthrough mode set to "off"')
      expect(mock.notices.at(-1)?.description).toContain('Direct MCP passthrough mode set to "off"')

      await Effect.runPromise(
        mock.commands.get("agy-mcp")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "clear" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain("Cleared all direct MCP passthrough servers")

      // /agy-codemode status + off
      await Effect.runPromise(
        mock.commands.get("agy-codemode")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-codemode" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain("Antigravity ACP Code Mode is currently")

      await Effect.runPromise(
        mock.commands.get("agy-codemode")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "off" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.text).toContain("Pure ACP")
      expect(mock.notices.at(-1)?.description).toContain("Pure ACP")

      // /agy-reset resets the current session and posts a visible notice
      await Effect.runPromise(
        mock.commands.get("agy-reset")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-reset" },
          delivery: "now",
        }),
      )
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain("Antigravity ACP session reset")
      expect(mock.notices.at(-1)?.description).toContain("mode: turbo")

      // /agy-reload refreshes discovered models and triggers ctx.provider.reload()
      let discoverCalls = 0
      setModelDiscovererForTests(async () => {
        discoverCalls += 1
        return [
          {
            id: "gemini-4-neon",
            name: "Gemini 4 Neon",
            family: "gemini",
            variants: [],
          },
          {
            id: "claude-sonnet-4-6",
            name: "Claude Sonnet 4.6",
            family: "claude",
            variants: [],
          },
        ]
      })
      const reloadsBefore = mock.getProviderReloadCount()
      await Effect.runPromise(
        mock.commands.get("agy-reload")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-reload" },
          delivery: "now",
        }),
      )
      expect(discoverCalls).toBe(1)
      expect(mock.getProviderReloadCount()).toBe(reloadsBefore + 1)
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain("Antigravity models refreshed: 2 models available")
      expect(mock.notices.at(-1)?.text).toContain("Gemini 4 Neon (`gemini-4-neon`)")
      expect(mock.notices.at(-1)?.text).toContain("Claude Sonnet 4.6 (`claude-sonnet-4-6`)")

      // /agy-reload surfaces discovery failure cleanly without calling provider.reload()
      setModelDiscovererForTests(async () => {
        throw new Error("agy binary unavailable")
      })
      const reloadsBeforeFail = mock.getProviderReloadCount()
      await Effect.runPromise(
        mock.commands.get("agy-reload")!.execute({
          sessionID: "ses-cmd",
          prompt: { text: "/agy-reload" },
          delivery: "now",
        }),
      )
      expect(mock.getProviderReloadCount()).toBe(reloadsBeforeFail)
      assertValidNotice(mock.notices.at(-1))
      expect(mock.notices.at(-1)?.description).toContain("Antigravity model reload failed: agy binary unavailable")
    } finally {
      await Effect.runPromise(Scope.close(scope, { _tag: "Success", value: undefined } as any))
    }
  })

  test("index.ts context, title, and compaction hooks strip antigravity-acp-notice messages for both ACP and non-ACP models", async () => {
    const mock = makeMockCtx()
    const scope = Effect.runSync(Scope.make())
    try {
      await Effect.runPromise(pluginDef.effect(mock.ctx).pipe(Scope.provide(scope)))

      const ctxHook = mock.hooks.get("context")?.[0]
      expect(ctxHook).toBeDefined()

      const makeNoticeMsg = (text: string) => ({
        role: "user",
        content: [{ type: "text", text }],
        metadata: { source: ACP_NOTICE_METADATA_SOURCE },
      })
      const realUserMsg = {
        role: "user",
        content: [{ type: "text", text: "Fix the failing build" }],
      }
      const otherSyntheticMsg = {
        role: "user",
        content: [{ type: "text", text: "Other plugin note" }],
        metadata: { source: "other-plugin" },
      }

      // 1. ACP model: strips antigravity-acp-notice while keeping real & other synthetic messages
      const acpInput: any = {
        sessionID: "ses-strip-acp",
        agent: "build",
        model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
        messages: [makeNoticeMsg("### Antigravity Quota"), realUserMsg, otherSyntheticMsg],
        system: ["outer"],
        tools: {},
      }
      await Effect.runPromise(ctxHook!(acpInput))
      expect(acpInput.messages).toHaveLength(2)
      expect(acpInput.messages[0]).toEqual(realUserMsg)
      expect(acpInput.messages[1]).toEqual(otherSyntheticMsg)

      // 2. Non-ACP model: also strips antigravity-acp-notice while sanitizing ACP-hosted tool parts
      const nonAcpInput: any = {
        sessionID: "ses-strip-non-acp",
        agent: "build",
        model: { providerID: "anthropic", id: "claude-sonnet-4-6" },
        messages: [
          makeNoticeMsg("Antigravity ACP mode: turbo"),
          realUserMsg,
          makeNoticeMsg("### Antigravity Quota"),
        ],
        system: ["outer"],
        tools: {},
      }
      await Effect.runPromise(ctxHook!(nonAcpInput))
      expect(nonAcpInput.messages).toHaveLength(1)
      expect(nonAcpInput.messages[0]).toEqual(realUserMsg)

      // 3. Only notice messages present: preserves non-empty input.messages for both ACP and non-ACP
      const onlyNoticeAcp: any = {
        sessionID: "ses-strip-only-acp",
        agent: "build",
        model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
        messages: [makeNoticeMsg("### Antigravity Quota")],
        system: [],
        tools: {},
      }
      await Effect.runPromise(ctxHook!(onlyNoticeAcp))
      expect(onlyNoticeAcp.messages).toHaveLength(1)

      const onlyNoticeNonAcp: any = {
        sessionID: "ses-strip-only-non-acp",
        agent: "build",
        model: { providerID: "openai", id: "gpt-5" },
        messages: [makeNoticeMsg("Antigravity ACP mode: auto")],
        system: [],
        tools: {},
      }
      await Effect.runPromise(ctxHook!(onlyNoticeNonAcp))
      expect(onlyNoticeNonAcp.messages).toHaveLength(1)

      // 4. Title hook skips notice messages and picks the real user prompt
      const titleInput: any = {
        sessionID: "ses-strip-title",
        model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
        messages: [makeNoticeMsg("### Antigravity Quota"), realUserMsg],
      }
      for (const cb of mock.hooks.get("title") ?? []) {
        await Effect.runPromise(cb(titleInput))
      }
      expect(titleInput.result).toBe("Fix the failing build")

      // 5. Compaction hook omits notice messages from local summary
      const compactionInput: any = {
        sessionID: "ses-strip-compact",
        model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
        messages: [makeNoticeMsg("SECRET_QUOTA_NOTICE_ONLY"), realUserMsg],
      }
      for (const cb of mock.hooks.get("compaction") ?? []) {
        await Effect.runPromise(cb(compactionInput))
      }
      expect(compactionInput.result?.summary).toContain("Fix the failing build")
      expect(compactionInput.result?.summary).not.toContain("SECRET_QUOTA_NOTICE_ONLY")
    } finally {
      await Effect.runPromise(Scope.close(scope, { _tag: "Success", value: undefined } as any))
    }
  })

  test("MCP passthrough modes (off | manual | dedup | all) deduplicate against active agy MCPs and react to live changes", async () => {
    const procs: any[] = []
    let activeAgyMcps: AgyMcpServerDescriptor[] = [
      {
        name: "Figma",
        normalizedName: normalizeMcpServerName("Figma"),
        transport: "http",
        normalizedUrl: normalizeMcpUrl("https://mcp.figma.com/mcp"),
        source: "global",
        sourcePath: "/mock/global/mcp_config.json",
      },
      {
        name: "fs-native",
        normalizedName: "fs-native",
        transport: "stdio",
        normalizedCommand: normalizeStdioSignature([
          "npx",
          "-y",
          "@modelcontextprotocol/server-filesystem",
          "/repo",
        ]),
        source: "workspace",
        sourcePath: "/mock/.agents/mcp_config.json",
      },
    ]

    const { ctx, store } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => activeAgyMcps,
      createProc: () => {
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateAvailableMcpServers([
        ["figma", { type: "remote", url: "https://mcp.figma.com/mcp/" }],
        [
          "localfs",
          {
            type: "local",
            command: ["npx", "--yes", "@modelcontextprotocol/server-filesystem@latest", "/repo"],
          },
        ],
        ["context7", { type: "remote", url: "https://mcp.context7.com/mcp" }],
        ["disabledSrv", { type: "remote", url: "https://disabled.test/mcp", disabled: true }],
      ])

      // 1. manual mode (default): surfaces `duplicateOf` info without auto-attaching
      const manualState = bridge.getState("ses-modes")
      expect(manualState.mcpPassthroughMode).toBe("manual")
      expect(manualState.agyMcpCount).toBe(2)
      expect(manualState.passthroughMcpServers).toEqual([])
      expect(manualState.availableMcpServers.find((s) => s.name === "figma")).toEqual({
        name: "figma",
        type: "remote",
        disabled: false,
        enabled: false,
        duplicateOf: { agyName: "Figma", matchBy: "name", source: "global" },
      })
      expect(manualState.availableMcpServers.find((s) => s.name === "localfs")).toEqual({
        name: "localfs",
        type: "local",
        disabled: false,
        enabled: false,
        duplicateOf: { agyName: "fs-native", matchBy: "command", source: "workspace" },
      })

      // 2. dedup mode: auto-attaches only non-duplicate enabled OpenCode MCPs (`context7`)
      const dedupState = await bridge.setMcpPassthroughMode("ses-modes", "dedup")
      expect(dedupState.mcpPassthroughMode).toBe("dedup")
      expect(dedupState.passthroughMcpServers).toEqual(["context7"])
      expect(dedupState.availableMcpServers.find((s) => s.name === "figma")).toMatchObject({
        enabled: false,
        skippedByDedup: true,
        duplicateOf: { agyName: "Figma", matchBy: "name", source: "global" },
      })
      expect(dedupState.availableMcpServers.find((s) => s.name === "localfs")).toMatchObject({
        enabled: false,
        skippedByDedup: true,
        duplicateOf: { agyName: "fs-native", matchBy: "command", source: "workspace" },
      })
      expect(dedupState.availableMcpServers.find((s) => s.name === "context7")).toEqual({
        name: "context7",
        type: "remote",
        disabled: false,
        enabled: true,
      })
      expect(store.get("antigravity-acp:passthrough-mcp:v2")).toEqual({
        mode: "dedup",
        servers: [],
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      const headers = { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-modes" }
      await readAllParts(
        (
          await lm.doStream({
            headers,
            prompt: [{ role: "user", content: [{ type: "text", text: "turn 1" }] }],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls[0].mcpServers.map((m: any) => m.name)).toEqual([
        "oc",
        "context7",
      ])

      // Live change: user disables `Figma` in agy -> next turn refreshes session on same proc with `figma` added!
      activeAgyMcps = activeAgyMcps.filter((s) => s.name !== "Figma")
      await readAllParts(
        (
          await lm.doStream({
            headers,
            prompt: [
              { role: "user", content: [{ type: "text", text: "turn 1" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "ok" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "turn 2" }] },
            ],
          } as any)
        ).stream,
      )
      expect(procs).toHaveLength(1)
      expect(procs[0].newSessionCalls[1].mcpServers.map((m: any) => m.name)).toEqual([
        "oc",
        "context7",
        "figma",
      ])

      // 3. all mode: injects every enabled OpenCode MCP regardless of agy duplicates
      const allState = await bridge.setMcpPassthroughMode("ses-modes", "all")
      expect(allState.passthroughMcpServers).toEqual(["context7", "figma", "localfs"])
      await readAllParts(
        (
          await lm.doStream({
            headers,
            prompt: [{ role: "user", content: [{ type: "text", text: "turn 3" }] }],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls[2].mcpServers.map((m: any) => m.name)).toEqual([
        "oc",
        "context7",
        "figma",
        "localfs",
      ])

      // 4. off mode: injects zero direct OpenCode MCPs (only `oc` relay in Code Mode)
      const offState = await bridge.setMcpPassthroughMode("ses-modes", "off")
      expect(offState.passthroughMcpServers).toEqual([])
      await readAllParts(
        (
          await lm.doStream({
            headers,
            prompt: [{ role: "user", content: [{ type: "text", text: "turn 4" }] }],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls[3].mcpServers.map((m: any) => m.name)).toEqual(["oc"])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("migrates legacy v1 string[] passthrough storage seamlessly into v2 { mode, servers }", async () => {
    const { ctx, store } = makeMockCtx({
      "antigravity-acp:passthrough-mcp:v1": ["context7", "linear"],
    })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
    })

    try {
      bridge.updateAvailableMcpServers([
        ["context7", { type: "remote", url: "https://mcp.context7.com/mcp" }],
        ["linear", { type: "remote", url: "https://mcp.linear.app/mcp" }],
      ])
      await bridge.loadPersistedPassthroughMcps()

      const st = bridge.getState("ses-migrate")
      expect(st.mcpPassthroughMode).toBe("manual")
      expect(st.passthroughMcpServers).toEqual(["context7", "linear"])

      // Switching mode writes v2 while preserving the migrated server allowlist
      await bridge.setMcpPassthroughMode("ses-migrate", "dedup")
      expect(store.get("antigravity-acp:passthrough-mcp:v2")).toEqual({
        mode: "dedup",
        servers: ["context7", "linear"],
      })

      // New bridge instance reads v2 directly
      const bridge2 = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
        pluginConfig: resolvePluginConfig(undefined, {}),
        discoverAgyMcps: () => [],
      })
      try {
        await bridge2.loadPersistedPassthroughMcps()
        expect(bridge2.getState("ses-migrate").mcpPassthroughMode).toBe("dedup")
        await bridge2.setMcpPassthroughMode("ses-migrate", "manual")
        expect(bridge2.getState("ses-migrate").passthroughMcpServers).toEqual([
          "context7",
          "linear",
        ])
      } finally {
        await bridge2.disposeAll()
      }
    } finally {
      await bridge.disposeAll()
    }
  })

  test("dedup mode filters duplicate <server>_* tools out of Code Mode oc relay while keeping core tools intact", async () => {
    const procs: any[] = []
    let activeAgyMcps: AgyMcpServerDescriptor[] = [
      {
        name: "github",
        normalizedName: "github",
        transport: "http",
        normalizedUrl: normalizeMcpUrl("https://api.githubcopilot.com/mcp"),
        source: "global",
        sourcePath: "/mock/mcp_config.json",
      },
    ]
    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
      discoverAgyMcps: () => activeAgyMcps,
      createProc: () => {
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateAvailableMcpServers([
        ["github", { type: "remote", url: "https://api.githubcopilot.com/mcp" }],
        ["linear", { type: "remote", url: "https://mcp.linear.app/mcp" }],
      ])

      const tools = {
        execute: { description: "Run code mode JS", input: { type: "object" } },
        search: { description: "Search tools", input: { type: "object" } },
        subagent: { description: "Delegate subagent", input: { type: "object" } },
        question: { description: "Ask user", input: { type: "object" } },
        github_create_issue: { description: "Create GH issue", input: { type: "object" } },
        github_list_prs: { description: "List GH PRs", input: { type: "object" } },
        linear_list_issues: { description: "List Linear issues", input: { type: "object" } },
      }
      bridge.updateContextSnapshot("ses-relay-dedup", {
        systemText: "",
        agent: "build",
        tools,
      })

      await bridge.mcpRelay.start()
      const relayUrl = bridge.mcpRelay.urlForSession("ses-relay-dedup")
      const headers: Record<string, string> = {
        "content-type": "application/json",
        ...Object.fromEntries(bridge.mcpRelay.authHeaders().map((h) => [h.name, h.value])),
      }
      const listTools = async (): Promise<string[]> => {
        const resp = await fetch(relayUrl, {
          method: "POST",
          headers,
          body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
        })
        const json = (await resp.json()) as any
        return (json.result?.tools ?? []).map((t: any) => t.name).sort()
      }

      // In dedup mode: github_* is excluded (duplicate in agy) AND linear_* is excluded
      // from `oc` because linear is directly attached via mcpServers (no double-injection);
      // execute/search/subagent remain protected.
      expect(await listTools()).toEqual(["execute", "search", "subagent"])
      expect(bridge.getState("ses-relay-dedup").relayedToolCount).toBe(3)

      // Start turn 1 so ACP session records the dedup + passthrough signature
      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-relay-dedup" },
            prompt: [{ role: "user", content: [{ type: "text", text: "turn 1" }] }],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls).toHaveLength(1)
      expect(procs[0].newSessionCalls[0].mcpServers.map((s: any) => s.name)).toEqual([
        "oc",
        "linear",
      ])

      // Live change: github disabled in agy -> github moves to direct mcpServers and turn 2 refreshes ACP session,
      // while remaining excluded from `oc` relay so it is never double-injected!
      activeAgyMcps = []
      expect(await listTools()).toEqual(["execute", "search", "subagent"])
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-relay-dedup" },
            prompt: [
              { role: "user", content: [{ type: "text", text: "turn 1" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "done" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "turn 2" }] },
            ],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls).toHaveLength(2)
      expect(procs[0].newSessionCalls[1].mcpServers.map((s: any) => s.name)).toEqual([
        "oc",
        "github",
        "linear",
      ])

      // Switching to manual mode (empty allowlist) does NOT attach github/linear directly,
      // so both top-level MCP tool prefixes return to the `oc` relay.
      activeAgyMcps = [
        {
          name: "github",
          normalizedName: "github",
          transport: "http",
          normalizedUrl: normalizeMcpUrl("https://api.githubcopilot.com/mcp"),
          source: "global",
          sourcePath: "/mock/mcp_config.json",
        },
      ]
      await bridge.setMcpPassthroughMode("ses-relay-dedup", "manual")
      expect(await listTools()).toEqual([
        "execute",
        "github_create_issue",
        "github_list_prs",
        "linear_list_issues",
        "search",
        "subagent",
      ])

      // Selecting linear in manual mode excludes linear_* from `oc` (no double-injection)
      // while keeping github_* in `oc` since github is not directly attached.
      await bridge.setPassthroughMcp("ses-relay-dedup", "linear", true)
      expect(await listTools()).toEqual([
        "execute",
        "github_create_issue",
        "github_list_prs",
        "search",
        "subagent",
      ])

      // Switching to `all` attaches both github and linear directly -> excludes both from `oc`.
      await bridge.setMcpPassthroughMode("ses-relay-dedup", "all")
      expect(await listTools()).toEqual(["execute", "search", "subagent"])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("filters expanded NATIVE_SHADOWED_TOOLS and relays host/OpenChamber custom tools in Pure ACP and Code Mode", async () => {
    const procs: any[] = []
    const activeAgyMcps: AgyMcpServerDescriptor[] = [
      {
        name: "github",
        normalizedName: "github",
        transport: "http",
        normalizedUrl: normalizeMcpUrl("https://api.githubcopilot.com/mcp"),
        source: "global",
        sourcePath: "/mock/mcp_config.json",
      },
    ]
    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
      discoverAgyMcps: () => activeAgyMcps,
      createProc: () => {
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateAvailableMcpServers([
        ["github", { type: "remote", url: "https://api.githubcopilot.com/mcp" }],
        ["linear", { type: "remote", url: "https://mcp.linear.app/mcp" }],
      ])

      const builtInAndCodeModeTools = {
        read: { description: "Read file", input: { type: "object" } },
        bash: { description: "Run shell", input: { type: "object" } },
        webfetch: { description: "Fetch URL", input: { type: "object" } },
        web_fetch: { description: "Fetch URL alt", input: { type: "object" } },
        websearch: { description: "Search web", input: { type: "object" } },
        web_search: { description: "Search web alt", input: { type: "object" } },
        todowrite: { description: "Write todos", input: { type: "object" } },
        todo_write: { description: "Write todos alt", input: { type: "object" } },
        todoread: { description: "Read todos", input: { type: "object" } },
        todo_read: { description: "Read todos alt", input: { type: "object" } },
        codesearch: { description: "Code search", input: { type: "object" } },
        code_search: { description: "Code search alt", input: { type: "object" } },
        question: { description: "Ask user", input: { type: "object" } },
        execute: { description: "Code Mode JS", input: { type: "object" } },
        search: { description: "Search tools", input: { type: "object" } },
        subagent: { description: "Delegate subagent", input: { type: "object" } },
        github_create_issue: { description: "Duplicate GH MCP tool", input: { type: "object" } },
        linear_list_issues: { description: "Direct Linear MCP tool", input: { type: "object" } },
      }

      // 1. Pure ACP with ONLY built-in / Code Mode / MCP tools: ZERO `oc` mounted, signature stays `pure`
      const pureSid = "ses-pure-host"
      await bridge.setCodeMode(pureSid, false)
      bridge.updateContextSnapshot(pureSid, {
        systemText: "",
        agent: "build",
        tools: builtInAndCodeModeTools,
      })
      expect(bridge.getState(pureSid).relayedToolCount).toBe(0)
      expect(bridge.getRelayedToolNames(pureSid)).toEqual([])

      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": pureSid },
            prompt: [{ role: "user", content: [{ type: "text", text: "pure turn 1" }] }],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls).toHaveLength(1)
      // Direct dedup MCP (`linear`) attaches, but `oc` is NOT attached!
      expect(procs[0].newSessionCalls[0].mcpServers.map((s: any) => s.name)).toEqual(["linear"])
      expect((bridge as any).sessions.get(pureSid).acpToolsSignature).toStartWith("pure\0")

      // 2. Pure ACP when OpenChamber / plugin injects custom non-MCP tools:
      //    `oc` attaches automatically with ONLY custom tools (no execute/search/subagent, no MCPs, no shadowed built-ins)
      bridge.updateContextSnapshot(pureSid, {
        systemText: "",
        agent: "build",
        tools: {
          ...builtInAndCodeModeTools,
          openchamber_preview: { description: "OpenChamber live preview", input: { type: "object" } },
          my_plugin_action: { description: "Custom plugin tool", input: { type: "object" } },
        },
      })
      expect(bridge.getState(pureSid).relayedToolCount).toBe(2)
      expect(bridge.getRelayedToolNames(pureSid).sort()).toEqual([
        "my_plugin_action",
        "openchamber_preview",
      ])

      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": pureSid },
            prompt: [
              { role: "user", content: [{ type: "text", text: "pure turn 1" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "ok" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "pure turn 2 with custom tools" }] },
            ],
          } as any)
        ).stream,
      )
      // Signature changed -> refreshed session on same proc with `oc` + deduplicated `linear`!
      expect(procs[0].newSessionCalls).toHaveLength(2)
      expect(procs[0].newSessionCalls[1].mcpServers.map((s: any) => s.name)).toEqual([
        "oc",
        "linear",
      ])
      expect((bridge as any).sessions.get(pureSid).acpToolsSignature).toStartWith("pure:host:")

      // Verify the live `oc` HTTP relay lists ONLY the two host custom tools
      const relayUrl = bridge.mcpRelay.urlForSession(pureSid)
      const headers: Record<string, string> = {
        "content-type": "application/json",
        ...Object.fromEntries(bridge.mcpRelay.authHeaders().map((h) => [h.name, h.value])),
      }
      const listResp = await fetch(relayUrl, {
        method: "POST",
        headers,
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      const listJson = (await listResp.json()) as any
      expect((listJson.result?.tools ?? []).map((t: any) => t.name).sort()).toEqual([
        "my_plugin_action",
        "openchamber_preview",
      ])

      // 3. Code Mode with execute/search/subagent + custom host tools + deduplicated direct MCPs:
      //    Shadowed built-ins (webfetch/websearch/todowrite/todoread/codesearch) & MCPs excluded from `oc`,
      //    while Code Mode core tools + custom host tools coexist cleanly alongside direct `linear`.
      const codeSid = "ses-code-host"
      bridge.updateContextSnapshot(codeSid, {
        systemText: "",
        agent: "build",
        tools: {
          ...builtInAndCodeModeTools,
          openchamber_preview: { description: "OpenChamber live preview", input: { type: "object" } },
        },
      })
      expect(bridge.getRelayedToolNames(codeSid).sort()).toEqual([
        "execute",
        "openchamber_preview",
        "search",
        "subagent",
      ])
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": codeSid },
            prompt: [{ role: "user", content: [{ type: "text", text: "code mode turn" }] }],
          } as any)
        ).stream,
      )
      expect(procs[1].newSessionCalls[0].mcpServers.map((s: any) => s.name)).toEqual([
        "oc",
        "linear",
      ])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("index.ts context hook preserves question and host custom tools in Pure ACP while stripping built-ins and Code Mode tools", async () => {
    const mock = makeMockCtx()
    const scope = Effect.runSync(Scope.make())
    await Effect.runPromise(
      (pluginDef as any).effect(mock.ctx).pipe(Effect.provideService(Scope.Scope, scope)),
    )

    try {
      const cmd = mock.commands.get("agy-codemode")
      expect(cmd).toBeDefined()
      await Effect.runPromise(
        cmd.execute({
          sessionID: "ses-ctx-pure",
          prompt: { text: "off" },
          delivery: "now",
        }),
      )

      const ctxHook = mock.hooks.get("context")?.[0]
      expect(ctxHook).toBeDefined()

      const input: any = {
        sessionID: "ses-ctx-pure",
        agent: "build",
        model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
        messages: [],
        system: ["outer prompt"],
        tools: {
          read: { description: "Read", input: { type: "object" } },
          webfetch: { description: "Fetch", input: { type: "object" } },
          execute: { description: "Code Mode JS", input: { type: "object" } },
          search: { description: "Search", input: { type: "object" } },
          question: { description: "Ask", input: { type: "object" } },
          openchamber_preview: { description: "Preview", input: { type: "object" } },
        },
      }
      await Effect.runPromise(ctxHook!(input))
      expect(input.system).toEqual([])
      expect(Object.keys(input.tools).sort()).toEqual(["openchamber_preview", "question"])
    } finally {
      await Effect.runPromise(Scope.close(scope, { _tag: "Success", value: undefined } as any))
    }
  })

  test("surfaces 401 OAuth-required remote MCP in getState(), /agy-mcp notice, and keeps it in oc relay", async () => {
    let figmaStatus = 401
    const upstream = await new Promise<{
      readonly url: string
      readonly close: () => Promise<void>
    }>((resolve, reject) => {
      const server = http.createServer((req, res) => {
        req.resume()
        req.on("end", () => {
          if (req.url?.startsWith("/figma")) {
            if (figmaStatus === 401) {
              res.writeHead(401, {
                "content-type": "application/json",
                "www-authenticate":
                  'Bearer resource_metadata="https://mcp.figma.com/.well-known/oauth-protected-resource", scope="mcp:connect"',
              })
              res.end(JSON.stringify({ error: "unauthorized" }))
              return
            }
            res.writeHead(200, { "content-type": "application/json" })
            res.end(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { tools: [] } }))
            return
          }
          res.writeHead(200, { "content-type": "application/json" })
          res.end(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { tools: [] } }))
        })
      })
      server.once("error", reject)
      server.listen(0, "127.0.0.1", () => {
        const addr = server.address()
        if (!addr || typeof addr === "string") {
          reject(new Error("failed to bind test server"))
          return
        }
        resolve({
          url: `http://127.0.0.1:${addr.port}`,
          close: () =>
            new Promise<void>((resClose) => {
              try {
                ;(server as any).closeAllConnections?.()
              } catch {}
              server.close(() => resClose())
            }),
        })
      })
    })

    const procs: any[] = []
    const notifiedSessions: string[] = []
    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(
      ctx,
      "/tmp/acp-enhancements-test",
      (sid) => notifiedSessions.push(sid),
      {
        pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
        discoverAgyMcps: () => [],
        createProc: () => {
          const p = makeFakeProc()
          procs.push(p)
          return p
        },
      },
    )

    try {
      bridge.updateAvailableMcpServers([
        ["figma", { type: "remote", url: `${upstream.url}/figma` }],
        [
          "linear",
          {
            type: "remote",
            url: `${upstream.url}/linear`,
            headers: { Authorization: "Bearer linear-key" },
          },
        ],
      ])

      const sid = "ses-oauth-proxy"
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Code Mode", input: { type: "object" } },
          search: { description: "Search", input: { type: "object" } },
          subagent: { description: "Subagent", input: { type: "object" } },
          figma_get_design_context: { description: "Figma design", input: { type: "object" } },
          linear_list_issues: { description: "Linear issues", input: { type: "object" } },
        },
      })

      // Before proxy probe: both figma and linear are excluded from `oc` relay.
      expect(bridge.getRelayedToolNames(sid).sort()).toEqual(["execute", "search", "subagent"])
      expect(
        bridge.getState(sid).availableMcpServers.find((s) => s.name === "figma")?.authRequired,
      ).toBeUndefined()

      // Start turn 1 so relay starts and registers /proxy/figma and /proxy/linear.
      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            prompt: [{ role: "user", content: [{ type: "text", text: "turn 1" }] }],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls).toHaveLength(1)
      const figmaMcp = procs[0].newSessionCalls[0].mcpServers.find((m: any) => m.name === "figma")
      expect(figmaMcp?.type).toBe("http")

      notifiedSessions.length = 0

      // Simulate `agy acp` probing `/proxy/figma` and getting upstream 401.
      const probe401 = await fetch(figmaMcp.url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(figmaMcp.headers.map((h: any) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }),
      })
      expect(probe401.status).toBe(401)

      // 1. State change notification fired immediately.
      expect(notifiedSessions).toContain(sid)

      // 2. getState() exposes authRequired: true for figma (and not linear).
      const stateAfter401 = bridge.getState(sid)
      expect(stateAfter401.availableMcpServers).toEqual([
        { name: "figma", type: "remote", disabled: false, enabled: true, authRequired: true },
        { name: "linear", type: "remote", disabled: false, enabled: true },
      ])

      // 3. /agy-mcp status notice includes the clear 401 hint.
      const notice = formatMcpStatusNotice(stateAfter401)
      expect(notice).toContain(
        "- figma (remote): DIRECT ON (401 auth required — OpenCode OAuth not forwarded; use Code Mode or sign in via agy)",
      )
      expect(notice).toContain("- linear (remote): DIRECT ON")
      expect(notice).not.toContain("linear (remote): DIRECT ON (401")

      // 4. `figma_*` is no longer excluded from `oc` relay while `linear_*` stays excluded.
      expect(bridge.getRelayedToolNames(sid).sort()).toEqual([
        "execute",
        "figma_get_design_context",
        "search",
        "subagent",
      ])
      const ocListResp = await fetch(bridge.mcpRelay.urlForSession(sid), {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(bridge.mcpRelay.authHeaders().map((h) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      const ocListJson = (await ocListResp.json()) as any
      expect((ocListJson.result?.tools ?? []).map((t: any) => t.name).sort()).toEqual([
        "execute",
        "figma_get_design_context",
        "search",
        "subagent",
      ])

      // 5. Turn 2 sees the updated excluded-prefix signature and refreshes the ACP session.
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            prompt: [
              { role: "user", content: [{ type: "text", text: "turn 1" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "ok" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "turn 2" }] },
            ],
          } as any)
        ).stream,
      )
      expect(procs[0].newSessionCalls).toHaveLength(2)

      // 6. Subsequent 200 clears authRequired and re-excludes figma_* from `oc`.
      figmaStatus = 200
      notifiedSessions.length = 0
      const probe200 = await fetch(figmaMcp.url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(figmaMcp.headers.map((h: any) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "initialize", params: {} }),
      })
      expect(probe200.status).toBe(200)
      expect(notifiedSessions).toContain(sid)
      const stateAfter200 = bridge.getState(sid)
      expect(
        stateAfter200.availableMcpServers.find((s) => s.name === "figma")?.authRequired,
      ).toBeUndefined()
      expect(formatMcpStatusNotice(stateAfter200)).not.toContain("401 auth required")
      expect(bridge.getRelayedToolNames(sid).sort()).toEqual(["execute", "search", "subagent"])
    } finally {
      await bridge.disposeAll()
      await upstream.close()
    }
  })

  test("enriches execute/subagent with generic relay wording, supports fallback namespace summary, and marks alwaysLoad on execute/subagent", async () => {
    const executeDesc = enrichMcpToolDescription("execute", "Run JS")
    expect(executeDesc).toContain("tools.<namespace>.<tool>")
    expect(executeDesc).toContain("search({ query })")
    expect(executeDesc).not.toContain("openchamber")
    expect(executeDesc).not.toContain("conversations")

    const executeWithFallback = enrichMcpToolDescription("execute", "Run JS", {
      codeModeFallbackSummary: "Available Code Mode namespaces: figma (50), openchamber (1), opencode (6)",
    })
    expect(executeWithFallback).toContain(
      "Available Code Mode namespaces: figma (50), openchamber (1), opencode (6)",
    )

    // `search` is not a top-level OpenCode v2 tool (it lives inside `execute`), so no special enrichment.
    expect(enrichMcpToolDescription("search", "Search tools")).toBe("Search tools")
    expect(enrichMcpToolDescription("custom_tool", "Raw desc")).toBe("Raw desc")

    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => makeFakeProc(),
    })

    try {
      const sid = "ses-codemode-hints"
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Run JS", input: { type: "object" } },
          subagent: { description: "Spawn subagent", input: { type: "object" } },
          custom_tool: { description: "Custom workspace tool", input: { type: "object" } },
        },
      })
      await bridge.mcpRelay.start()

      const headers = {
        "content-type": "application/json",
        ...Object.fromEntries(bridge.mcpRelay.authHeaders().map((h) => [h.name, h.value])),
      }
      const url = bridge.mcpRelay.urlForSession(sid)

      const initResp = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }),
      })
      const initJson = (await initResp.json()) as any
      const instructions = String(initJson.result?.instructions ?? "")
      expect(instructions).toContain("`execute`")
      expect(instructions).toContain("`subagent`")
      expect(instructions).toContain("`search(...)`")
      expect(instructions).not.toContain("OpenChamber")
      expect(instructions).not.toContain("conversations")

      const listResp = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} }),
      })
      const listJson = (await listResp.json()) as any
      const byName = new Map<string, any>(
        (listJson.result?.tools ?? []).map((t: any) => [t.name, t]),
      )
      expect(byName.get("execute")?.description).toBe(executeDesc)
      expect(byName.get("execute")?._meta).toEqual({ "antigravity/alwaysLoad": true })
      expect(byName.get("subagent")?._meta).toEqual({ "antigravity/alwaysLoad": true })
      expect(byName.get("custom_tool")?._meta).toBeUndefined()
    } finally {
      await bridge.disposeAll()
    }
  })
})


describe("Fail-closed ACP session setup", () => {
  const prompt = [{ role: "user", content: [{ type: "text", text: "Test setup" }] }]
  const rpcError = (code: number, status?: string) => Object.assign(new Error("RPC rejected"), {
    acpCode: code, ...(status ? { acpData: { status } } : {}),
  })

  test.each([
    [-32000, undefined, "agy_auth_failed"],
    [-32603, undefined, "agy_start_failed"],
    [-32602, "RESOURCE_EXHAUSTED", "quota_cooldown"],
  ] as const)("model selection error %s (%s) stops before prompt without fallback", async (code, status, raw) => {
    const { ctx } = makeMockCtx()
    const proc = makeFakeProc()
    let fallbackCalls = 0
    proc.setModel = async () => { throw rpcError(code, status) }
    proc.setConfigOption = async () => { fallbackCalls++ }
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      createProc: () => proc,
      discoverAgyMcps: () => [],
    })
    try {
      const lm = bridge.createLanguageModel("gemini-4-neon")
      const res = await lm.doStream({
        prompt, headers: { "x-opencode-session-id": "setup-failure", "x-opencode-request-kind": "primary" },
      } as any)
      const parts = await readAllParts(res.stream)
      expect(parts.at(-1)?.finishReason?.raw).toBe(raw)
      expect(parts.some((p) => p.type === "error")).toBe(false)
      expect(fallbackCalls).toBe(0)
      expect(proc.promptCalls).toHaveLength(0)
      expect(bridge.isCircuitOpenForModel("gemini-4-neon")).toBe(raw === "quota_cooldown")
      expect(bridge.isCircuitOpenForModel("claude-opus-5-5")).toBe(false)
    } finally { await bridge.disposeAll() }
  })

  test("config option fallback must complete successfully before prompting", async () => {
    const { ctx } = makeMockCtx()
    const proc = makeFakeProc()
    const fallbackCalls: string[] = []
    proc.setModel = async () => { throw rpcError(-32601) }
    proc.setConfigOption = async (_id: string, key: string) => {
      fallbackCalls.push(key)
      throw rpcError(-32603)
    }
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      createProc: () => proc, discoverAgyMcps: () => [],
    })
    try {
      const res = await bridge.createLanguageModel("gemini-4-neon").doStream({
        prompt, headers: { "x-opencode-session-id": "setup-fallback", "x-opencode-request-kind": "primary" },
      } as any)
      expect((await readAllParts(res.stream)).at(-1)?.finishReason?.raw).toBe("agy_start_failed")
      expect(fallbackCalls).toEqual(["model"])
      expect(proc.promptCalls).toHaveLength(0)
    } finally { await bridge.disposeAll() }
  })

  test("startup failure produces a terminal local stop rather than a retryable error", async () => {
    const { ctx } = makeMockCtx()
    const proc = makeFakeProc()
    proc.authenticate = async () => { throw rpcError(-32000) }
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      createProc: () => proc, discoverAgyMcps: () => [],
    })
    try {
      const res = await bridge.createLanguageModel("gemini-4-neon").doStream({
        prompt, headers: { "x-opencode-session-id": "setup-auth", "x-opencode-request-kind": "primary" },
      } as any)
      expect((await readAllParts(res.stream)).at(-1)?.finishReason?.raw).toBe("agy_auth_failed")
      expect(proc.promptCalls).toHaveLength(0)
    } finally { await bridge.disposeAll() }
  })
})


describe("Acknowledged and serialized ACP modes", () => {
  const prompt = [{ role: "user", content: [{ type: "text", text: "Mode test" }] }]
  const request = (id: string) => ({
    prompt, headers: { "x-opencode-session-id": id, "x-opencode-request-kind": "primary" },
  } as any)

  test("advertised modes are read from modes or config options", () => {
    expect(extractAdvertisedModes({ modes: { availableModes: [{ id: "plan" }, { id: "default" }, { id: "turbo" }] } }))
      .toEqual(["plan", "default"])
    expect(extractAdvertisedModes({ configOptions: [{ id: "mode", options: [{ value: "auto" }, { value: "default" }] }] }))
      .toEqual(["auto", "default"])
    expect(extractAdvertisedModes({})).toBeUndefined()
  })

  test("startup explicitly applies default and stops before a prompt when mode is refused", async () => {
    const { ctx } = makeMockCtx()
    const proc = makeFakeProc({ onSetMode: () => { throw new Error("mode rejected") } })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      pluginConfig: resolvePluginConfig({ defaultMode: "default" }, {}),
      createProc: () => proc, discoverAgyMcps: () => [],
    })
    try {
      const out = await bridge.createLanguageModel("gemini-4-neon").doStream(request("mode-refused"))
      expect((await readAllParts(out.stream)).at(-1)?.finishReason?.raw).toBe("agy_start_failed")
      expect(proc.setModeCalls).toEqual([{ sid: "acp-sess-1", mode: "default" }])
      expect(proc.promptCalls).toHaveLength(0)
      expect(bridge.getState("mode-refused").connected).toBe(false)
    } finally { await bridge.disposeAll() }
  })

  test("unadvertised Auto falls back only to acknowledged Ask and remains visible", async () => {
    const { ctx } = makeMockCtx()
    const proc = makeFakeProc({ onNewSession: () => ({
      sessionId: "mode-capability", modes: { availableModes: [{ id: "default" }, { id: "plan" }] },
    }) })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      createProc: () => proc, discoverAgyMcps: () => [],
    })
    try {
      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts((await lm.doStream(request("mode-capability"))).stream)
      expect(proc.setModeCalls.map((call: any) => call.mode)).toEqual(["default"])
      expect(bridge.getState("mode-capability").mode).toBe("default")
      const state = await bridge.setMode("mode-capability", "auto")
      expect(state.mode).toBe("default")
      expect(state.lastError).toContain('did not advertise "auto"')
      expect(proc.setModeCalls).toHaveLength(1)
    } finally { await bridge.disposeAll() }
  })

  test("a failed live mode change preserves the last acknowledged mode and disconnects", async () => {
    const { ctx } = makeMockCtx()
    const proc = makeFakeProc()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      createProc: () => proc, discoverAgyMcps: () => [],
    })
    try {
      await readAllParts((await bridge.createLanguageModel("gemini-4-neon").doStream(request("mode-failure"))).stream)
      proc.setMode = async () => { throw new Error("mode refused") }
      const state = await bridge.setMode("mode-failure", "plan")
      expect(state.mode).toBe("auto")
      expect(state.connected).toBe(false)
      expect(state.lastError).toContain("did not acknowledge")
    } finally { await bridge.disposeAll() }
  })

  test("concurrent live mode selections settle in invocation order", async () => {
    const { ctx } = makeMockCtx()
    const proc = makeFakeProc()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-enhancements-test", undefined, {
      createProc: () => proc, discoverAgyMcps: () => [],
    })
    try {
      await readAllParts((await bridge.createLanguageModel("gemini-4-neon").doStream(request("mode-serial"))).stream)
      const original = proc.setMode
      const entered = Promise.withResolvers<void>()
      const release = Promise.withResolvers<void>()
      proc.setMode = async (sid: string, mode: string) => {
        await original(sid, mode)
        if (mode === "plan") { entered.resolve(); await release.promise }
      }
      const first = bridge.setMode("mode-serial", "plan")
      await entered.promise
      const second = bridge.setMode("mode-serial", "accept-edits")
      await Promise.resolve()
      expect(bridge.getState("mode-serial").mode).toBe("auto")
      expect(proc.setModeCalls.map((call: any) => call.mode)).toEqual(["auto", "plan"])
      release.resolve()
      expect((await first).mode).toBe("plan")
      expect((await second).mode).toBe("accept-edits")
      expect(proc.setModeCalls.map((call: any) => call.mode)).toEqual(["auto", "plan", "accept-edits"])
    } finally { await bridge.disposeAll() }
  })
})
