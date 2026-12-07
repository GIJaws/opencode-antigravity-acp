import { describe, expect, test } from "bun:test"
import { Effect, Stream } from "effect"
import { resolvePluginConfig } from "../src/config.js"
import {
  ACP_PROVIDER_ID,
  TEXT_ONLY_HANDOFF_HEADER,
  buildTextOnlyHandoffPromptBlocks,
  buildThinAcpPromptBlocks,
} from "../src/history-sanitizer.js"
import {
  apiInstructionsSignature,
  buildApiInstructionsDelta,
  extractApiInstructionsFromSystem,
  hasApiInstructionDelta,
  normalizeApiInstructionEntries,
  renderApiInstructionBlock,
  renderApiInstructionsAppend,
} from "../src/host-instructions.js"
import plugin from "../src/index.js"
import { SessionBridgeManager } from "../src/session-bridge.js"

const SAMPLE_CODEMODE_CATALOG = `# Code Mode

## Code Mode tools (call only inside \`execute\`)

- openchamber (1 tool, none shown) // OpenChamber projects and sessions
- opencode (6 tools, 1 shown) // OpenCode tools
  - tools.opencode.worktree_list(): Promise<unknown>`

const LEAD_VALUE = "## You are a lead\n\nOwn one direction of work and delegate via session.create."
const LEAD_BRIEF_V1 = "This lead has no brief yet. Write it with lead.brief once the assignment is clear."
const LEAD_BRIEF_V2 = "Goal: ship host instruction forwarding.\nStrand 1: implement & verify."
const CHECKOUT_V1 = "This session works in `/repo`, on branch `main`."
const CHECKOUT_V2 = "This session works in `/repo`, on branch `feat/api-instructions`."
const MEMORY_VALUE = "Cross-session memory index:\n- Prefer concise summaries"

async function readAllParts(stream: ReadableStream<any>): Promise<any[]> {
  const reader = stream.getReader()
  const out: any[] = []
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    out.push(value)
  }
  return out
}

function makeMockCtx(opts?: {
  readonly liveEntries?: () => Array<{ key: string; value: unknown }> | Promise<Array<{ key: string; value: unknown }>>
  readonly includeInstructionsApi?: boolean
}) {
  const storage = new Map<string, any>()
  const includeApi = opts?.includeInstructionsApi ?? Boolean(opts?.liveEntries)
  const ctx: any = {
    location: { directory: "/tmp/acp-host-instructions-test" },
    storage: {
      get: (k: string) => Effect.succeed(storage.get(k)),
      set: (k: string, v: any) =>
        Effect.sync(() => {
          storage.set(k, v)
        }),
      remove: (k: string) =>
        Effect.sync(() => {
          storage.delete(k)
        }),
    },
    session: {
      get: () => Effect.succeed({ location: { directory: "/tmp/acp-host-instructions-test" } }),
      update: () => Effect.void,
      ...(includeApi
        ? {
            instructions: {
              entry: {
                list: () =>
                  Effect.promise(async () => ({
                    data: opts?.liveEntries ? await opts.liveEntries() : [],
                  })),
              },
            },
          }
        : {}),
    },
    permission: {
      assert: () => Effect.void,
    },
  }
  return { ctx, storage }
}

function makeFakeProc(opts?: {
  readonly supportsAppend?: boolean
  readonly resumeSucceeds?: boolean
}) {
  const supportsAppend = opts?.supportsAppend ?? true
  const resumeSucceeds = opts?.resumeSucceeds ?? false
  let sessionSeq = 0
  const newSessionCalls: Array<{
    readonly cwd: string
    readonly mcpServers: readonly any[]
    readonly systemPromptAppend?: string
  }> = []
  const resumeSessionCalls: Array<{
    readonly sessionId: string
    readonly cwd: string
    readonly mcpServers: readonly any[]
    readonly systemPromptAppend?: string
  }> = []
  const promptCalls: Array<{ readonly sessionId: string; readonly blocks: readonly any[] }> = []

  const proc: any = {
    isClosed: false,
    supportsSystemPromptAppend: () => supportsAppend,
    agentCapabilities: supportsAppend
      ? { _meta: { antigravity: { systemPrompt: { append: true } } } }
      : {},
    newSessionCalls,
    resumeSessionCalls,
    promptCalls,
    initialize: async () => ({
      agentCapabilities: proc.agentCapabilities,
    }),
    authenticate: async () => undefined,
    newSession: async (params: any) => {
      newSessionCalls.push({
        cwd: params.cwd,
        mcpServers: params.mcpServers ?? [],
        systemPromptAppend: params.systemPromptAppend,
      })
      return { sessionId: `acp-sess-${++sessionSeq}` }
    },
    resumeSession: async (params: any) => {
      resumeSessionCalls.push({
        sessionId: params.sessionId,
        cwd: params.cwd,
        mcpServers: params.mcpServers ?? [],
        systemPromptAppend: params.systemPromptAppend,
      })
      if (!resumeSucceeds) throw new Error("not found")
      return { sessionId: params.sessionId }
    },
    closeSession: async () => undefined,
    setModel: async () => undefined,
    setMode: async () => undefined,
    setConfigOption: async () => undefined,
    prompt: async (sessionId: string, blocks: readonly any[]) => {
      promptCalls.push({ sessionId, blocks })
      return { stopReason: "end_turn" }
    },
    cancel: async () => undefined,
    dispose: async () => {
      proc.isClosed = true
    },
  }
  return proc
}

describe("host-instructions helpers (api/* extraction, rendering, and diffing)", () => {
  test("extractApiInstructionsFromSystem reads ONLY api/* keys, ignores core/*, and sanitizes unsafe lines", () => {
    const system = [
      "Outer build agent prompt",
      {
        text: "Combined instructions",
        metadata: {
          experimental: {
            instructions: [
              { key: "core/environment", text: "OS: mac" },
              { key: "core/date", text: "2026-12-02" },
              { key: "core/instructions", text: "AGENTS.md content" },
              { key: "core/skill-guidance", text: "Skills list" },
              { key: "core/mcp-guidance", text: "MCP guidance" },
              { key: "core/codemode", text: SAMPLE_CODEMODE_CATALOG },
              { key: "core/codemode-agents", text: "agent() and llm() guidance" },
              {
                key: "api/openchamber.lead",
                text: `<context key="openchamber.lead">\n${LEAD_VALUE}\n</context>`,
              },
              {
                key: "api/openchamber.checkout",
                text: `<context key="openchamber.checkout">\n${CHECKOUT_V1}\n</context>\nDo not call tools.opencode.session_move here.`,
              },
            ],
          },
        },
      },
    ]

    const extracted = extractApiInstructionsFromSystem(system)
    expect([...extracted.keys()]).toEqual(["openchamber.checkout", "openchamber.lead"])
    expect(extracted.get("openchamber.lead")).toBe(
      `<context key="openchamber.lead">\n${LEAD_VALUE}\n</context>`,
    )
    expect(extracted.get("openchamber.checkout")).not.toContain("tools.opencode.")
    expect(extracted.get("openchamber.checkout")).toContain("on branch `main`")
    expect(renderApiInstructionsAppend(extracted)).not.toContain("AGENTS.md")
    expect(renderApiInstructionsAppend(extracted)).not.toContain("codemode-agents")
  })

  test("normalizeApiInstructionEntries matches input.system rendering identically (zero false diffs)", () => {
    const fromSystem = extractApiInstructionsFromSystem([
      {
        metadata: {
          experimental: {
            instructions: [
              {
                key: "api/openchamber.lead",
                text: `<context key="openchamber.lead">\n${LEAD_VALUE}\n</context>`,
              },
              {
                key: "api/openchamber.meta",
                text: `<context key="openchamber.meta">\n${JSON.stringify({ mode: "lead" }, null, 2)}\n</context>`,
              },
            ],
          },
        },
      },
    ])

    const fromEntryList = normalizeApiInstructionEntries([
      { key: "openchamber.lead", value: LEAD_VALUE },
      { key: "openchamber.meta", value: { mode: "lead" } },
    ])

    expect(apiInstructionsSignature(fromSystem)).toBe(apiInstructionsSignature(fromEntryList))
    expect(buildApiInstructionsDelta(fromSystem, fromEntryList)).toBeUndefined()
  })

  test("buildApiInstructionsDelta reports added, updated, and removed keys cleanly", () => {
    const prev = normalizeApiInstructionEntries([
      { key: "openchamber.checkout", value: CHECKOUT_V1 },
      { key: "openchamber.lead", value: LEAD_VALUE },
      { key: "openchamber.lead-brief", value: LEAD_BRIEF_V1 },
    ])
    const next = normalizeApiInstructionEntries([
      { key: "openchamber.lead", value: LEAD_VALUE },
      { key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 },
      { key: "openchamber.memory", value: MEMORY_VALUE },
    ])

    const delta = buildApiInstructionsDelta(prev, next)
    expect(delta).toBeDefined()
    expect(delta).toContain('The context under "openchamber.checkout" no longer applies. Disregard it.')
    expect(delta).toContain(
      'The context under "openchamber.lead-brief" changed and supersedes the previous value:',
    )
    expect(delta).toContain(LEAD_BRIEF_V2)
    expect(delta).toContain('<context key="openchamber.memory">')
    expect(delta).not.toContain("openchamber.lead\"")
    expect(delta).not.toContain(LEAD_VALUE)
  })

  test("hasApiInstructionDelta matches only api/* keys", () => {
    expect(hasApiInstructionDelta({ "api/openchamber.lead-brief": "hash" })).toBe(true)
    expect(hasApiInstructionDelta({ "core/date": "h1", "api/t3-code": "h2" })).toBe(true)
    expect(hasApiInstructionDelta({ "core/date": "h1", "core/codemode": "h2" })).toBe(false)
    expect(hasApiInstructionDelta(undefined)).toBe(false)
    expect(hasApiInstructionDelta([])).toBe(false)
  })
})

describe("SessionBridgeManager api/* forwarding (Option B: initial systemPrompt.append + live delta)", () => {
  test("forwards api/* alongside deduplicated core/codemode in + Code Mode, and delivers mid-session updates as delta without recreating acpSessionId", async () => {
    let liveEntries: Array<{ key: string; value: unknown }> = [
      { key: "openchamber.lead", value: LEAD_VALUE },
      { key: "openchamber.lead-brief", value: LEAD_BRIEF_V1 },
      { key: "openchamber.checkout", value: CHECKOUT_V1 },
    ]
    const { ctx } = makeMockCtx({ liveEntries: () => liveEntries })
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({ supportsAppend: true })
        procs.push(p)
        return p
      },
    })

    try {
      const sid = "ses-lead-live"
      const initialApi = normalizeApiInstructionEntries(liveEntries)
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object" } } },
        codeModeCatalog: SAMPLE_CODEMODE_CATALOG,
        apiInstructions: initialApi,
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")

      // Turn 1: initial api/* + core/codemode delivered via systemPrompt.append
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "What is your role?" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      expect(procs).toHaveLength(1)
      expect(procs[0].newSessionCalls).toHaveLength(1)
      const append1 = String(procs[0].newSessionCalls[0].systemPromptAppend ?? "")
      expect(append1).toContain("# Code Mode")
      expect(append1).toContain('<context key="openchamber.lead">')
      expect(append1).toContain(LEAD_VALUE)
      expect(append1).toContain(LEAD_BRIEF_V1)
      // Order: core/codemode first, then api/* (recency weight matching OpenCode)
      expect(append1.indexOf("# Code Mode")).toBeLessThan(
        append1.indexOf('<context key="openchamber.lead">'),
      )
      // Turn 1 prompt has only the user message (no redundant delta block)
      expect(procs[0].promptCalls[0].blocks).toEqual([{ type: "text", text: "What is your role?" }])

      // Mid-session update: lead.brief updated + checkout removed + memory added
      liveEntries = [
        { key: "openchamber.lead", value: LEAD_VALUE },
        { key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 },
        { key: "openchamber.memory", value: MEMORY_VALUE },
      ]
      bridge.markApiInstructionsDirty(sid)

      // Turn 2: MUST keep the SAME live acpSessionId and prepend ONLY the concise delta
      await readAllParts(
        (
          await lm.doStream({
            prompt: [
              { role: "user", content: [{ type: "text", text: "What is your role?" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "I am a lead." }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "Check the brief now" }] },
            ],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      expect(procs[0].newSessionCalls).toHaveLength(1) // NO session teardown!
      expect(procs[0].promptCalls).toHaveLength(2)
      expect(procs[0].promptCalls[1].sessionId).toBe(procs[0].promptCalls[0].sessionId)
      const turn2Blocks = procs[0].promptCalls[1].blocks
      expect(turn2Blocks).toHaveLength(2)
      expect(turn2Blocks[0].text).toContain(
        'The context under "openchamber.lead-brief" changed and supersedes the previous value:',
      )
      expect(turn2Blocks[0].text).toContain(LEAD_BRIEF_V2)
      expect(turn2Blocks[0].text).toContain(
        'The context under "openchamber.checkout" no longer applies. Disregard it.',
      )
      expect(turn2Blocks[0].text).toContain('<context key="openchamber.memory">')
      expect(turn2Blocks[0].text).not.toContain(LEAD_VALUE)
      expect(turn2Blocks[1]).toEqual({ type: "text", text: "Check the brief now" })

      // Turn 3: no further updates -> zero delta injected
      await readAllParts(
        (
          await lm.doStream({
            prompt: [
              { role: "user", content: [{ type: "text", text: "What is your role?" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "I am a lead." }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "Check the brief now" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "Brief noted." }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "Next step" }] },
            ],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      expect(procs[0].promptCalls[2].blocks).toEqual([{ type: "text", text: "Next step" }])
    } finally {
      await bridge.disposeAll()
    }
  })

  test("pre-warmed 0-turn session refreshes in-place on Turn 1 when api/* arrives, without redundant refresh if live entry.list already had fresher data", async () => {
    // Part A: no entry.list API -> pre-warmed session gets api/* from Turn 1 context hook
    {
      const { ctx } = makeMockCtx({ includeInstructionsApi: false })
      const procs: any[] = []
      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
        pluginConfig: resolvePluginConfig(undefined, {}),
        discoverAgyMcps: () => [],
        createProc: () => {
          const p = makeFakeProc({ supportsAppend: true })
          procs.push(p)
          return p
        },
      })
      try {
        const sid = "ses-warm-api"
        await bridge.warmSession(sid)
        // Wait for background warm to finish
        for (let i = 0; i < 30 && procs[0]?.newSessionCalls.length !== 1; i++) {
          await new Promise((r) => setTimeout(r, 10))
        }
        expect(procs[0].newSessionCalls).toHaveLength(1)
        expect(procs[0].newSessionCalls[0].systemPromptAppend).toBeUndefined()

        // Turn 1 context hook arrives with api/* (even without codeModeCatalog!)
        bridge.updateContextSnapshot(sid, {
          systemText: "",
          agent: "build",
          tools: {},
          apiInstructions: normalizeApiInstructionEntries([
            { key: "openchamber.lead", value: LEAD_VALUE },
          ]),
        })

        const lm = bridge.createLanguageModel("gemini-4-neon")
        await readAllParts(
          (
            await lm.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text: "Hello lead" }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )

        // Refreshed in-place on the SAME proc before Turn 1
        expect(procs).toHaveLength(1)
        expect(procs[0].newSessionCalls).toHaveLength(2)
        expect(procs[0].newSessionCalls[1].systemPromptAppend).toContain(
          '<context key="openchamber.lead">',
        )
      } finally {
        await bridge.disposeAll()
      }
    }

    // Part B: live entry.list ALREADY served fresher lead-brief v2 during warm;
    // Turn 1 context hook brings frozen initial_values v1 -> MUST NOT trigger redundant refresh
    {
      const { ctx } = makeMockCtx({
        liveEntries: () => [
          { key: "openchamber.lead", value: LEAD_VALUE },
          { key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 },
        ],
      })
      const procs: any[] = []
      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
        pluginConfig: resolvePluginConfig(undefined, {}),
        discoverAgyMcps: () => [],
        createProc: () => {
          const p = makeFakeProc({ supportsAppend: true })
          procs.push(p)
          return p
        },
      })
      try {
        const sid = "ses-warm-live-fresh"
        // Pre-populate tools snapshot so toolSignature doesn't trigger a refresh
        bridge.updateContextSnapshot(sid, {
          systemText: "",
          agent: "build",
          tools: { execute: { description: "Run JS", input: { type: "object" } } },
          codeModeCatalog: SAMPLE_CODEMODE_CATALOG,
          apiInstructions: normalizeApiInstructionEntries([
            { key: "openchamber.lead", value: LEAD_VALUE },
            { key: "openchamber.lead-brief", value: LEAD_BRIEF_V1 },
          ]),
        })
        await bridge.warmSession(sid)
        for (let i = 0; i < 30 && procs[0]?.newSessionCalls.length !== 1; i++) {
          await new Promise((r) => setTimeout(r, 10))
        }
        expect(procs[0].newSessionCalls).toHaveLength(1)
        expect(procs[0].newSessionCalls[0].systemPromptAppend).toContain(LEAD_BRIEF_V2)

        const lm = bridge.createLanguageModel("gemini-4-neon")
        await readAllParts(
          (
            await lm.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text: "Hi" }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )

        expect(procs[0].newSessionCalls).toHaveLength(1) // No redundant recreate!
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  test("resumeSession forwards latest live api/* snapshot instead of stale initial_values", async () => {
    const { ctx, storage } = makeMockCtx({
      liveEntries: () => [
        { key: "openchamber.lead", value: LEAD_VALUE },
        { key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 },
        { key: "openchamber.checkout", value: CHECKOUT_V2 },
      ],
    })
    const sid = "ses-resume-latest-api"
    storage.set(`antigravity-acp:session:${sid}`, "acp-persisted-1")

    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({ supportsAppend: true, resumeSucceeds: true })
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object" } } },
        codeModeCatalog: SAMPLE_CODEMODE_CATALOG,
        apiInstructions: normalizeApiInstructionEntries([
          { key: "openchamber.lead", value: LEAD_VALUE },
          { key: "openchamber.lead-brief", value: LEAD_BRIEF_V1 },
        ]),
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Resume work" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      expect(procs[0].resumeSessionCalls).toHaveLength(1)
      const resumedAppend = String(procs[0].resumeSessionCalls[0].systemPromptAppend ?? "")
      expect(resumedAppend).toContain(LEAD_BRIEF_V2)
      expect(resumedAppend).toContain(CHECKOUT_V2)
      expect(resumedAppend).not.toContain(LEAD_BRIEF_V1)
    } finally {
      await bridge.disposeAll()
    }
  })

  test("Pure ACP mode and older agy without systemPrompt.append skip both initial api/* and mid-session deltas", async () => {
    // 1. Pure ACP mode -> zero systemPromptAppend and zero delta
    {
      let liveEntries = [{ key: "openchamber.lead", value: LEAD_VALUE }]
      const { ctx } = makeMockCtx({ liveEntries: () => liveEntries })
      const procs: any[] = []
      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
        pluginConfig: resolvePluginConfig(undefined, {}),
        discoverAgyMcps: () => [],
        createProc: () => {
          const p = makeFakeProc({ supportsAppend: true })
          procs.push(p)
          return p
        },
      })
      try {
        const sid = "ses-pure-no-api"
        await bridge.setCodeMode(sid, false)
        bridge.updateContextSnapshot(sid, {
          systemText: "",
          agent: "build",
          tools: {},
          apiInstructions: normalizeApiInstructionEntries(liveEntries),
        })
        const lm = bridge.createLanguageModel("gemini-4-neon")
        await readAllParts(
          (
            await lm.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text: "Pure turn 1" }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )
        expect(procs[0].newSessionCalls[0].systemPromptAppend).toBeUndefined()

        liveEntries = [{ key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 }]
        bridge.markApiInstructionsDirty(sid)
        await readAllParts(
          (
            await lm.doStream({
              prompt: [
                { role: "user", content: [{ type: "text", text: "Pure turn 1" }] },
                {
                  role: "assistant",
                  content: [{ type: "text", text: "ok" }],
                  providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
                },
                { role: "user", content: [{ type: "text", text: "Pure turn 2" }] },
              ],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )
        expect(procs[0].promptCalls[1].blocks).toEqual([{ type: "text", text: "Pure turn 2" }])
      } finally {
        await bridge.disposeAll()
      }
    }

    // 2. Older agy without systemPrompt.append -> silently skips both initial api/* and deltas
    {
      let liveEntries = [{ key: "openchamber.lead", value: LEAD_VALUE }]
      const { ctx } = makeMockCtx({ liveEntries: () => liveEntries })
      const procs: any[] = []
      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
        pluginConfig: resolvePluginConfig(undefined, {}),
        discoverAgyMcps: () => [],
        createProc: () => {
          const p = makeFakeProc({ supportsAppend: false })
          procs.push(p)
          return p
        },
      })
      try {
        const sid = "ses-legacy-agy"
        bridge.updateContextSnapshot(sid, {
          systemText: "",
          agent: "build",
          tools: { execute: { description: "Run JS", input: { type: "object" } } },
          apiInstructions: normalizeApiInstructionEntries(liveEntries),
        })
        const lm = bridge.createLanguageModel("gemini-4-neon")
        await readAllParts(
          (
            await lm.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text: "Legacy turn 1" }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )
        expect(procs[0].newSessionCalls[0].systemPromptAppend).toBeUndefined()
        expect(procs[0].promptCalls[0].blocks).toEqual([{ type: "text", text: "Legacy turn 1" }])

        liveEntries = [{ key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 }]
        bridge.markApiInstructionsDirty(sid)
        await readAllParts(
          (
            await lm.doStream({
              prompt: [
                { role: "user", content: [{ type: "text", text: "Legacy turn 1" }] },
                {
                  role: "assistant",
                  content: [{ type: "text", text: "ok" }],
                  providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
                },
                { role: "user", content: [{ type: "text", text: "Legacy turn 2" }] },
              ],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )
        expect(procs[0].promptCalls[1].blocks).toEqual([{ type: "text", text: "Legacy turn 2" }])
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  test("monotonic apiInstructionsVersion retains updates that arrive while entry.list is in flight", async () => {
    let callCount = 0
    let releaseFirstFetch!: () => void
    const firstFetchGate = new Promise<void>((r) => {
      releaseFirstFetch = r
    })
    let liveEntries: Array<{ key: string; value: unknown }> = [
      { key: "openchamber.lead-brief", value: LEAD_BRIEF_V1 },
    ]

    const { ctx } = makeMockCtx({
      liveEntries: async () => {
        callCount++
        if (callCount === 2) {
          await firstFetchGate
          return [{ key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 }]
        }
        return liveEntries
      },
    })

    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({ supportsAppend: true })
        procs.push(p)
        return p
      },
    })

    try {
      const sid = "ses-concurrent-api-update"
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object" } } },
        apiInstructions: normalizeApiInstructionEntries(liveEntries),
      })
      const lm = bridge.createLanguageModel("gemini-4-neon")

      // Turn 1 (callCount === 1)
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Turn 1" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      // Mark dirty -> Turn 2 starts and pauses inside fetchLiveApiInstructions (callCount === 2)
      bridge.markApiInstructionsDirty(sid)
      const turn2Promise = lm.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "Turn 1" }] },
          {
            role: "assistant",
            content: [{ type: "text", text: "r1" }],
            providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
          },
          { role: "user", content: [{ type: "text", text: "Turn 2" }] },
        ],
        headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
      } as any)

      // While Turn 2's entry.list is in flight, another update lands (v3)
      for (let i = 0; i < 20 && callCount < 2; i++) {
        await new Promise((r) => setTimeout(r, 5))
      }
      liveEntries = [
        { key: "openchamber.lead-brief", value: LEAD_BRIEF_V2 },
        { key: "openchamber.memory", value: MEMORY_VALUE },
      ]
      bridge.markApiInstructionsDirty(sid)
      releaseFirstFetch()
      await readAllParts((await turn2Promise).stream)

      // Turn 2 delivered v2; Turn 3 MUST still detect dirty version and deliver memory addition!
      expect(procs[0].promptCalls[1].blocks[0].text).toContain(LEAD_BRIEF_V2)
      expect(procs[0].promptCalls[1].blocks[0].text).not.toContain(MEMORY_VALUE)

      await readAllParts(
        (
          await lm.doStream({
            prompt: [
              { role: "user", content: [{ type: "text", text: "Turn 1" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "r1" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "Turn 2" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "r2" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "Turn 3" }] },
            ],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      expect(procs[0].promptCalls[2].blocks[0].text).toContain(MEMORY_VALUE)
      expect(procs[0].promptCalls[2].blocks[1]).toEqual({ type: "text", text: "Turn 3" })
    } finally {
      await bridge.disposeAll()
    }
  })

  test("index.ts wires context hook for api/* and subscribes to session.instructions.updated without triggering interrupt", async () => {
    let contextHook: ((input: any) => Effect.Effect<void>) | undefined
    let subscribedTypes: string[] = []
    let rpcHandlers: Record<string, (input: any) => Effect.Effect<any>> = {}

    let releaseEvents!: () => void
    const eventsGate = new Promise<void>((r) => {
      releaseEvents = r
    })
    const events = [
      {
        type: "session.instructions.updated",
        data: { sessionID: "ses-idx-api", delta: { "core/date": "h1" } },
      },
      {
        type: "session.instructions.updated",
        data: { sessionID: "ses-idx-api", delta: { "api/openchamber.lead-brief": "h2" } },
      },
    ]

    const ctx: any = {
      location: { directory: "/tmp/acp-index-api-test" },
      options: {},
      storage: {
        get: () => Effect.succeed(undefined),
        set: () => Effect.void,
        remove: () => Effect.void,
      },
      mcp: { transform: () => Effect.void },
      provider: { transform: () => Effect.void, reload: () => Effect.void },
      aisdk: { hook: () => Effect.void },
      session: {
        hook: (name: string, fn: any) => {
          if (name === "context") contextHook = fn
          return Effect.void
        },
        get: () => Effect.succeed({ location: { directory: "/tmp/acp-index-api-test" } }),
        update: () => Effect.void,
        synthetic: () => Effect.succeed({}),
      },
      command: { transform: () => Effect.void },
      rpc: {
        register: (_def: any, handlers: any) => {
          rpcHandlers = handlers
          return Effect.void
        },
      },
      event: {
        subscribe: (opts: any) => {
          subscribedTypes = opts?.types ?? []
          return Stream.fromEffect(Effect.promise(() => eventsGate)).pipe(
            Stream.flatMap(() => Stream.fromIterable(events)),
          )
        },
      },
      permission: { assert: () => Effect.void },
    }

    const dirtyCalls: string[] = []
    const interruptCalls: string[] = []
    const capturedSnapshots: Array<{ readonly sessionID: string; readonly input: any }> = []
    const origUpdateSnapshot = SessionBridgeManager.prototype.updateContextSnapshot
    const origMarkDirty = SessionBridgeManager.prototype.markApiInstructionsDirty
    const origInterrupt = SessionBridgeManager.prototype.handleInterrupt

    SessionBridgeManager.prototype.updateContextSnapshot = function (sessionID, input) {
      capturedSnapshots.push({ sessionID, input })
      return origUpdateSnapshot.call(this, sessionID, input)
    }
    SessionBridgeManager.prototype.markApiInstructionsDirty = function (sessionID) {
      dirtyCalls.push(sessionID)
      return origMarkDirty.call(this, sessionID)
    }
    SessionBridgeManager.prototype.handleInterrupt = function (sessionID, reason) {
      interruptCalls.push(`${sessionID}:${reason}`)
      return origInterrupt.call(this, sessionID, reason)
    }

    try {
      await Effect.runPromise(
        Effect.scoped(
          Effect.gen(function* () {
            yield* (plugin as any).effect(ctx)
            expect(contextHook).toBeDefined()
            expect(subscribedTypes).toContain("session.instructions.updated")

            // Code Mode ON -> extracts api/* alongside core/codemode
            const inputCm: any = {
              sessionID: "ses-idx-api",
              model: { providerID: ACP_PROVIDER_ID },
              agent: "build",
              system: [
                "Outer prompt",
                {
                  metadata: {
                    experimental: {
                      instructions: [
                        { key: "core/instructions", text: "SHOULD_NOT_LEAK" },
                        { key: "core/codemode-agents", text: "SHOULD_NOT_LEAK_AGENTS" },
                        { key: "core/codemode", text: SAMPLE_CODEMODE_CATALOG },
                        {
                          key: "api/openchamber.lead",
                          text: renderApiInstructionBlock("openchamber.lead", LEAD_VALUE),
                        },
                      ],
                    },
                  },
                },
              ],
              messages: [],
              tools: { execute: { description: "Run JS", input: { type: "object" } } },
            }
            yield* contextHook!(inputCm)
            expect(inputCm.system).toEqual([])
            const cmSnap = capturedSnapshots.find((s) => s.sessionID === "ses-idx-api")
            expect(cmSnap?.input.apiInstructions?.get("openchamber.lead")).toContain(LEAD_VALUE)
            expect(cmSnap?.input.apiInstructions?.size).toBe(1)

            // Pure ACP -> skips api/* completely
            yield* rpcHandlers.setCodeMode({ sessionID: "ses-idx-pure", codeModeEnabled: false })
            const inputPure: any = {
              sessionID: "ses-idx-pure",
              model: { providerID: ACP_PROVIDER_ID },
              agent: "build",
              system: [
                {
                  metadata: {
                    experimental: {
                      instructions: [
                        {
                          key: "api/openchamber.lead",
                          text: renderApiInstructionBlock("openchamber.lead", LEAD_VALUE),
                        },
                      ],
                    },
                  },
                },
              ],
              messages: [],
              tools: {},
            }
            yield* contextHook!(inputPure)
            const pureSnap = capturedSnapshots.find((s) => s.sessionID === "ses-idx-pure")
            expect(pureSnap?.input.apiInstructions).toBeUndefined()

            // Now release the event stream AFTER ses-idx-api exists in the bridge
            releaseEvents()
            yield* Effect.promise(() => new Promise((r) => setTimeout(r, 20)))
          }),
        ),
      )

      expect(interruptCalls.filter((c) => c.startsWith("ses-idx-api:"))).toEqual([])
      // Only the api/* event triggers markApiInstructionsDirty (not the core/date event)
      expect(dirtyCalls).toEqual(["ses-idx-api"])
    } finally {
      SessionBridgeManager.prototype.updateContextSnapshot = origUpdateSnapshot
      SessionBridgeManager.prototype.markApiInstructionsDirty = origMarkDirty
      SessionBridgeManager.prototype.handleInterrupt = origInterrupt
    }
  })
})

describe("Trailing consecutive role:user messages (multi-quote / synthetic + user turns)", () => {
  test("buildThinAcpPromptBlocks preserves all consecutive trailing user messages in order and excludes earlier turns", () => {
    const imgB64 = Buffer.from("fake-png-bytes").toString("base64")
    const blocks = buildThinAcpPromptBlocks([
      { role: "user", content: [{ type: "text", text: "Earlier turn question" }] },
      { role: "assistant", content: [{ type: "text", text: "Earlier assistant reply" }] },
      {
        role: "user",
        content: [
          { type: "text", text: "Quote #1: option 1 -> yes" },
          { type: "file", data: `data:image/png;base64,${imgB64}`, mediaType: "image/png", filename: "q1.png" },
        ],
      },
      { role: "user", content: [{ type: "text", text: "Quote #2: legacy agy -> skip" }] },
      { role: "user", content: [{ type: "text", text: "Quote #3: custom agents -> not yet" }] },
      { role: "user", content: [{ type: "text", text: "Go ahead and implement" }] },
    ] as any)

    expect(blocks).toHaveLength(5)
    expect(blocks[0]).toEqual({ type: "text", text: "Quote #1: option 1 -> yes" })
    expect(blocks[1]).toEqual({ type: "image", data: imgB64, mimeType: "image/png" })
    expect(blocks[2]).toEqual({ type: "text", text: "Quote #2: legacy agy -> skip" })
    expect(blocks[3]).toEqual({ type: "text", text: "Quote #3: custom agents -> not yet" })
    expect(blocks[4]).toEqual({ type: "text", text: "Go ahead and implement" })
    expect(JSON.stringify(blocks)).not.toContain("Earlier turn question")
  })

  test("buildTextOnlyHandoffPromptBlocks keeps all trailing user messages (and attachments) as the active turn instead of folding them into history", () => {
    const imgB64 = Buffer.from("handoff-png").toString("base64")

    // 1. With prior foreign assistant history
    const withHistory = buildTextOnlyHandoffPromptBlocks([
      { role: "user", content: [{ type: "text", text: "Old turn" }] },
      { role: "assistant", content: [{ type: "text", text: "Foreign model reply" }] },
      {
        role: "user",
        content: [
          { type: "text", text: "Quote #1 -> yes" },
          { type: "file", data: `data:image/png;base64,${imgB64}`, mediaType: "image/png", filename: "shot.png" },
        ],
      },
      { role: "user", content: [{ type: "text", text: "Quote #2 -> skip" }] },
    ] as any)

    expect(withHistory).toHaveLength(4)
    expect((withHistory[0] as any).text).toContain(TEXT_ONLY_HANDOFF_HEADER)
    expect((withHistory[0] as any).text).toContain("[Historical user]: Old turn")
    expect((withHistory[0] as any).text).toContain("[Historical assistant]: Foreign model reply")
    expect((withHistory[0] as any).text).not.toContain("Quote #1")
    expect(withHistory[1]).toEqual({ type: "text", text: "Quote #1 -> yes" })
    expect(withHistory[2]).toEqual({ type: "image", data: imgB64, mimeType: "image/png" })
    expect(withHistory[3]).toEqual({ type: "text", text: "Quote #2 -> skip" })

    // 2. Brand-new Turn 1 with multiple consecutive user messages (no prior assistant turns)
    const brandNewMulti = buildTextOnlyHandoffPromptBlocks([
      { role: "user", content: [{ type: "text", text: "Quote #1 -> yes" }] },
      { role: "user", content: [{ type: "text", text: "Quote #2 -> skip" }] },
      { role: "user", content: [{ type: "text", text: "Quote #3 -> not yet" }] },
    ] as any)

    expect(brandNewMulti).toEqual([
      { type: "text", text: "Quote #1 -> yes" },
      { type: "text", text: "Quote #2 -> skip" },
      { type: "text", text: "Quote #3 -> not yet" },
    ])
  })

  test("doStream end-to-end forwards all consecutive multi-quote user messages on an active ACP session", async () => {
    const { ctx } = makeMockCtx()
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-host-instructions-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({ supportsAppend: true })
        procs.push(p)
        return p
      },
    })

    try {
      const sid = "ses-multi-quote"
      const lm = bridge.createLanguageModel("gemini-4-neon")

      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Evaluate options" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      await readAllParts(
        (
          await lm.doStream({
            prompt: [
              { role: "user", content: [{ type: "text", text: "Evaluate options" }] },
              {
                role: "assistant",
                content: [{ type: "text", text: "Here are 3 options" }],
                providerOptions: { [ACP_PROVIDER_ID]: { acp: true } },
              },
              { role: "user", content: [{ type: "text", text: "Quote 1: 可以" }] },
              { role: "user", content: [{ type: "text", text: "Quote 2: 跳过" }] },
              { role: "user", content: [{ type: "text", text: "Quote 3: 先不" }] },
            ],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      expect(procs[0].promptCalls[1].blocks).toEqual([
        { type: "text", text: "Quote 1: 可以" },
        { type: "text", text: "Quote 2: 跳过" },
        { type: "text", text: "Quote 3: 先不" },
      ])
    } finally {
      await bridge.disposeAll()
    }
  })
})
