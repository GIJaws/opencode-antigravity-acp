import { describe, expect, test } from "bun:test"
import { Effect, Stream } from "effect"
import fs from "node:fs"
import http from "node:http"
import os from "node:os"
import path from "node:path"
import { AcpProcess, supportsAcpSystemPromptAppend } from "../src/acp-client.js"
import {
  CODEMODE_BRIDGE_HEADER,
  extractCoreCodeModeCatalog,
  filterCodeModeCatalog,
  normalizeCodeModeNamespace,
  summarizeCodeModeNamespaces,
} from "../src/codemode-catalog.js"
import { resolvePluginConfig } from "../src/config.js"
import { ACP_PROVIDER_ID } from "../src/history-sanitizer.js"
import plugin from "../src/index.js"
import { McpRelayServer } from "../src/mcp-relay.js"
import { SessionBridgeManager } from "../src/session-bridge.js"

const SAMPLE_RAW_CATALOG = [
  "# Code Mode",
  "",
  "The tools listed below can only be called inside `execute` (not as direct tool calls). Other tools are called directly.",
  "",
  "- search(query: string): Promise<Array<{ name: string; signature: string }>>",
  "",
  "## Code Mode tools (call only inside `execute`)",
  "",
  "- figma (50 tools, 2 shown) // Figma design API",
  "  - tools.figma.get_file(args: { fileKey: string }): Promise<unknown> // Get file",
  "  - tools.figma.get_node(args: { fileKey: string; nodeId: string }): Promise<unknown> // Get node",
  "- gongfeng_mcp (8 tools, 1 shown)",
  "  - tools.gongfeng_mcp.list_mrs(args: { project: string }): Promise<unknown>",
  "- openchamber (1 tool)",
  "  - tools.openchamber.session.list(args?: { limit?: number }): Promise<unknown> // List sessions",
  "- openchamber_memory (2 tools)",
  "  - tools.openchamber_memory.read(args: { key: string }): Promise<unknown>",
  "  - tools.openchamber_memory.write(args: { key: string; value: string }): Promise<unknown>",
  "- opencode (7 tools)",
  "  - tools.opencode.session.rename(args: { title: string }): Promise<unknown> // Rename session",
  "  - tools.opencode.session.move(args: { directory: string }): Promise<unknown> // Move session cwd",
  "  - tools.opencode.session.search(args: { query: string }): Promise<unknown> // Search sessions",
  "  - tools.opencode.session.read(args: { sessionID: string }): Promise<unknown> // Read session",
  "  - tools.opencode.worktree_create(args: { name?: string }): Promise<unknown> // Create worktree",
  "  - tools.opencode.models(): Promise<unknown> // List models",
  "  - tools.opencode.read_mcp_resource(args: { uri: string }): Promise<unknown> // Read MCP resource",
  "- tapd (12 tools, 1 shown)",
  "  - tools.tapd.list_stories(args: { workspace_id: string }): Promise<unknown>",
].join("\n")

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

function makeMockCtx(dir = "/tmp/acp-codemode-test") {
  const store = new Map<string, any>()
  const ctx: any = {
    location: { directory: dir },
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
      get: () => Effect.succeed({ location: { directory: dir } }),
      update: () => Effect.void,
      synthetic: () => Effect.succeed({}),
      hook: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    permission: {
      assert: () => Effect.void,
    },
  }
  return { ctx, store }
}

function makeFakeProc(opts?: {
  readonly supportsAppend?: boolean
  readonly onNewSession?: (params: any) => Promise<void> | void
  readonly onResumeSession?: (params: any) => Promise<void> | void
}) {
  let seq = 0
  const newSessionCalls: any[] = []
  const resumeSessionCalls: any[] = []
  const closedSessionIds: string[] = []
  const promptCalls: Array<{ readonly sessionId: string }> = []
  const supportsAppend = opts?.supportsAppend ?? true
  const proc: any = {
    isClosed: false,
    newSessionCalls,
    resumeSessionCalls,
    closedSessionIds,
    promptCalls,
    agentCapabilities: supportsAppend
      ? { _meta: { antigravity: { systemPrompt: { append: true } } } }
      : {},
    supportsSystemPromptAppend: () => supportsAppend,
    initialize: async () => ({
      agentCapabilities: proc.agentCapabilities,
    }),
    authenticate: async () => ({}),
    newSession: async (params: any) => {
      newSessionCalls.push(params)
      await opts?.onNewSession?.(params)
      return { sessionId: `acp-ses-${++seq}` }
    },
    resumeSession: async (params: any) => {
      resumeSessionCalls.push(params)
      await opts?.onResumeSession?.(params)
      return { sessionId: params.sessionId }
    },
    closeSession: async (sessionId: string) => {
      closedSessionIds.push(sessionId)
    },
    setMode: async () => {},
    setModel: async () => {},
    prompt: async (sessionId: string) => {
      promptCalls.push({ sessionId })
      return { stopReason: "end_turn" }
    },
    notifyCancel: () => {},
    dispose: async () => {
      proc.isClosed = true
    },
  }
  return proc
}

function startTestServer(
  handler: (req: http.IncomingMessage, res: http.ServerResponse) => void,
): Promise<{ readonly url: string; readonly close: () => Promise<void> }> {
  return new Promise((resolve, reject) => {
    const server = http.createServer(handler)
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
}

describe("Code Mode catalog extraction, filtering, and summarization", () => {
  test("extractCoreCodeModeCatalog reads ONLY core/codemode and ignores all other instruction keys", () => {
    const system = [
      "You are an outer agent persona prompt.",
      {
        text: "Combined outer prompt text",
        metadata: {
          experimental: {
            instructions: [
              { key: "core/agent", text: "AGENT_PERSONA_SECRET" },
              { key: "core/instructions", text: "AGENTS_MD_SECRET" },
              { key: "core/environment", text: "ENV_SECRET" },
              { key: "core/skill-guidance", text: "SKILL_SECRET" },
              { key: "core/mcp-guidance", text: "MCP_GUIDANCE_SECRET" },
              { key: "core/codemode", text: SAMPLE_RAW_CATALOG },
            ],
          },
        },
      },
    ]

    const extracted = extractCoreCodeModeCatalog(system)
    expect(extracted).toBe(SAMPLE_RAW_CATALOG)
    expect(extracted).not.toContain("AGENT_PERSONA_SECRET")
    expect(extracted).not.toContain("AGENTS_MD_SECRET")
    expect(extracted).not.toContain("ENV_SECRET")
    expect(extracted).not.toContain("SKILL_SECRET")

    expect(extractCoreCodeModeCatalog([])).toBeUndefined()
    expect(
      extractCoreCodeModeCatalog([
        {
          metadata: {
            experimental: {
              instructions: [
                { key: "core/agent", text: "only agent" },
                { key: "core/codemode", text: "   \n  " },
              ],
            },
          },
        },
      ]),
    ).toBeUndefined()
  })

  test("filterCodeModeCatalog deduplicates excluded namespaces case/separator-insensitively and strips only opencode.session.move", () => {
    const filtered = filterCodeModeCatalog(SAMPLE_RAW_CATALOG, {
      excludedNamespaces: new Set(["TAPD", "gongfeng-mcp"]),
    })

    // Bridge header prepended cleanly
    expect(filtered.startsWith(CODEMODE_BRIDGE_HEADER)).toBe(true)
    expect(filtered).toContain("`oc` MCP")
    expect(filtered).toContain("`search(...)`")

    // Intro `- search(...)` signature preserved (not mistaken for a namespace)
    expect(filtered).toContain("- search(query: string): Promise<")

    // Excluded namespaces dropped (including separator/case variants `gongfeng-mcp` -> `gongfeng_mcp`, `TAPD` -> `tapd`)
    expect(filtered).not.toContain("- tapd (")
    expect(filtered).not.toContain("tools.tapd.")
    expect(filtered).not.toContain("- gongfeng_mcp (")
    expect(filtered).not.toContain("tools.gongfeng_mcp.")

    // Non-excluded namespaces retained (including `figma`, `openchamber`, `openchamber_memory`)
    expect(filtered).toContain("- figma (50 tools, 2 shown)")
    expect(filtered).toContain("tools.figma.get_file")
    expect(filtered).toContain("- openchamber (1 tool)")
    expect(filtered).toContain("tools.openchamber.session.list")
    expect(filtered).toContain("- openchamber_memory (2 tools)")

    // Within `opencode`: `session.move` stripped & count decremented 7 -> 6, while all other opencode tools remain!
    expect(filtered).toContain("- opencode (6 tools)")
    expect(filtered).not.toContain("session.move")
    expect(filtered).not.toContain("session_move")
    expect(filtered).toContain("tools.opencode.session.rename")
    expect(filtered).toContain("tools.opencode.session.search")
    expect(filtered).toContain("tools.opencode.session.read")
    expect(filtered).toContain("tools.opencode.worktree_create")
    expect(filtered).toContain("tools.opencode.models")
    expect(filtered).toContain("tools.opencode.read_mcp_resource")

    // Excluding `openchamber` must NOT accidentally exclude `openchamber_memory`
    const excludeOpenChamberOnly = filterCodeModeCatalog(SAMPLE_RAW_CATALOG, {
      excludedNamespaces: new Set(["openchamber"]),
    })
    expect(excludeOpenChamberOnly).not.toContain("- openchamber (1 tool)")
    expect(excludeOpenChamberOnly).toContain("- openchamber_memory (2 tools)")
  })

  test("filterCodeModeCatalog handles opencode shown counts, empty-after-strip opencode, and all-excluded catalog", () => {
    const partialOpencode = [
      "# Code Mode",
      "## Code Mode tools (call only inside `execute`)",
      "- opencode (7 tools, 2 shown)",
      "  - tools.opencode.session_move({ dir }) // Move cwd",
      "    extra wrapped continuation line",
      "  - tools.opencode.session.search({ query }) // Search",
    ].join("\n")

    const filteredPartial = filterCodeModeCatalog(partialOpencode, {
      excludedNamespaces: new Set(),
    })
    expect(filteredPartial).toContain("- opencode (6 tools, 1 shown)")
    expect(filteredPartial).not.toContain("session_move")
    expect(filteredPartial).not.toContain("extra wrapped continuation line")
    expect(filteredPartial).toContain("tools.opencode.session.search")

    // When `opencode` only contained `session.move` and nothing else remains, drop the whole catalog
    const onlySessionMove = [
      "# Code Mode",
      "## Code Mode tools (call only inside `execute`)",
      "- opencode (1 tool)",
      "  - tools.opencode.session.move({ directory })",
    ].join("\n")
    expect(
      filterCodeModeCatalog(onlySessionMove, { excludedNamespaces: new Set() }),
    ).toBe("")

    // When every namespace is excluded, return empty string (no useless empty catalog injected)
    const allExcluded = filterCodeModeCatalog(SAMPLE_RAW_CATALOG, {
      excludedNamespaces: new Set([
        "figma",
        "gongfeng-mcp",
        "openchamber",
        "openchamber-memory",
        "opencode",
        "tapd",
      ]),
    })
    expect(allExcluded).toBe("")

    // Opt-out stripSessionMove: false preserves session.move
    const keepMove = filterCodeModeCatalog(onlySessionMove, {
      excludedNamespaces: new Set(),
      stripSessionMove: false,
    })
    expect(keepMove).toContain("tools.opencode.session.move")
    expect(normalizeCodeModeNamespace("My_MCP.Server")).toBe("my-mcp-server")
  })

  test("summarizeCodeModeNamespaces builds compact 1-line fallback summary and truncates large catalogs", () => {
    const filtered = filterCodeModeCatalog(SAMPLE_RAW_CATALOG, {
      excludedNamespaces: new Set(["tapd", "gongfeng-mcp"]),
    })
    expect(summarizeCodeModeNamespaces(filtered)).toBe(
      "Available Code Mode namespaces: figma (50), openchamber (1), openchamber_memory (2), opencode (6)",
    )
    expect(summarizeCodeModeNamespaces("")).toBeUndefined()
    expect(summarizeCodeModeNamespaces("# Code Mode\n- search(query: string): Promise<any>")).toBeUndefined()

    const many = [
      "## Code Mode tools (call only inside `execute`)",
      ...Array.from({ length: 23 }, (_, i) => `- ns_${i + 1} (${i + 1} tools)`),
    ].join("\n")
    const summary = summarizeCodeModeNamespaces(many)
    expect(summary).toContain("ns_1 (1)")
    expect(summary).toContain("ns_20 (20)")
    expect(summary).toContain("+3 more")
    expect(summary).not.toContain("ns_21")
  })
})

describe("AcpProcess systemPrompt.append capability gating on wire", () => {
  test("supportsAcpSystemPromptAppend detects exact capability shape", () => {
    expect(supportsAcpSystemPromptAppend(undefined)).toBe(false)
    expect(supportsAcpSystemPromptAppend({})).toBe(false)
    expect(supportsAcpSystemPromptAppend({ _meta: { antigravity: {} } })).toBe(false)
    expect(
      supportsAcpSystemPromptAppend({
        _meta: { antigravity: { systemPrompt: { append: false } } },
      }),
    ).toBe(false)
    expect(
      supportsAcpSystemPromptAppend({
        _meta: { antigravity: { systemPrompt: { append: true } } },
      }),
    ).toBe(true)
  })

  test("AcpProcess sends _meta.antigravity.systemPrompt.append on session/new and session/resume ONLY when advertised", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "acp-sp-append-test-"))
    const scriptPath = path.join(tmpDir, "fake-agy.mjs")
    const captureWithCap = path.join(tmpDir, "capture-on.jsonl")
    const captureWithoutCap = path.join(tmpDir, "capture-off.jsonl")

    fs.writeFileSync(
      scriptPath,
      `#!/usr/bin/env node
import fs from "node:fs";
import readline from "node:readline";
const captureFile = process.env.FAKE_AGY_CAPTURE;
const advertise = process.env.FAKE_AGY_ADVERTISE === "1";
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (captureFile) fs.appendFileSync(captureFile, JSON.stringify(msg) + "\\n");
  if (msg.method === "initialize") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        agentCapabilities: advertise
          ? { _meta: { antigravity: { systemPrompt: { append: true } } } }
          : {}
      }
    }) + "\\n");
  } else if (msg.method === "session/new") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      result: { sessionId: "ses-new-1" }
    }) + "\\n");
  } else if (msg.method === "session/resume") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      result: { sessionId: msg.params.sessionId }
    }) + "\\n");
  } else if (msg.id !== undefined) {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) + "\\n");
  }
});
`,
      { mode: 0o755 },
    )

    const prevCapture = process.env.FAKE_AGY_CAPTURE
    const prevAdvertise = process.env.FAKE_AGY_ADVERTISE

    try {
      // 1. Capable agy: advertises systemPrompt.append: true
      process.env.FAKE_AGY_CAPTURE = captureWithCap
      process.env.FAKE_AGY_ADVERTISE = "1"
      const procOn = new AcpProcess({ cwd: tmpDir, binaryPath: scriptPath })
      try {
        await procOn.initialize()
        expect(procOn.supportsSystemPromptAppend()).toBe(true)
        await procOn.newSession({
          cwd: tmpDir,
          mcpServers: [],
          systemPromptAppend: "# Code Mode catalog",
        })
        await procOn.resumeSession({
          sessionId: "ses-prev",
          cwd: tmpDir,
          mcpServers: [],
          systemPromptAppend: "# Code Mode resumed",
        })
        await procOn.newSession({ cwd: tmpDir, mcpServers: [] })
      } finally {
        await procOn.dispose()
      }

      const msgsOn = fs
        .readFileSync(captureWithCap, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l))
      const newWithAppend = msgsOn.find(
        (m) => m.method === "session/new" && m.params?._meta !== undefined,
      )
      const resumeWithAppend = msgsOn.find((m) => m.method === "session/resume")
      const newWithoutAppend = msgsOn.find(
        (m) => m.method === "session/new" && m.params?._meta === undefined,
      )
      expect(newWithAppend?.params?._meta).toEqual({
        antigravity: { systemPrompt: { append: "# Code Mode catalog" } },
      })
      expect(resumeWithAppend?.params?._meta).toEqual({
        antigravity: { systemPrompt: { append: "# Code Mode resumed" } },
      })
      expect(newWithoutAppend).toBeDefined()

      // 2. Older agy: does NOT advertise systemPrompt.append
      process.env.FAKE_AGY_CAPTURE = captureWithoutCap
      process.env.FAKE_AGY_ADVERTISE = "0"
      const procOff = new AcpProcess({ cwd: tmpDir, binaryPath: scriptPath })
      try {
        await procOff.initialize()
        expect(procOff.supportsSystemPromptAppend()).toBe(false)
        await procOff.newSession({
          cwd: tmpDir,
          mcpServers: [],
          systemPromptAppend: "# Should not be sent",
        })
        await procOff.resumeSession({
          sessionId: "ses-prev",
          cwd: tmpDir,
          mcpServers: [],
          systemPromptAppend: "# Should not be sent either",
        })
      } finally {
        await procOff.dispose()
      }

      const msgsOff = fs
        .readFileSync(captureWithoutCap, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l))
      for (const m of msgsOff.filter(
        (x) => x.method === "session/new" || x.method === "session/resume",
      )) {
        expect(m.params?._meta).toBeUndefined()
      }
    } finally {
      if (prevCapture === undefined) delete process.env.FAKE_AGY_CAPTURE
      else process.env.FAKE_AGY_CAPTURE = prevCapture
      if (prevAdvertise === undefined) delete process.env.FAKE_AGY_ADVERTISE
      else process.env.FAKE_AGY_ADVERTISE = prevAdvertise
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})

describe("SessionBridgeManager & index.ts dynamic Code Mode catalog alignment", () => {
  test("dedup mode forwards filtered catalog via systemPromptAppend, keeps 401 figma live on refresh, and keeps execute description lean", async () => {
    let figmaStatus = 200
    const upstream = await startTestServer((req, res) => {
      req.resume()
      if (figmaStatus === 401) {
        res.writeHead(401, { "content-type": "application/json" })
        res.end(JSON.stringify({ error: "invalid_token" }))
        return
      }
      res.writeHead(200, { "content-type": "application/json" })
      res.end(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { protocolVersion: "2025-03-26" } }))
    })

    const { ctx } = makeMockCtx()
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-codemode-test", undefined, {
      pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
      discoverAgyMcps: () => [
        {
          name: "tapd",
          normalizedName: "tapd",
          transport: "stdio",
          source: "global",
          sourcePath: "/mock/mcp_config.json",
        },
      ],
      createProc: () => {
        const p = makeFakeProc({ supportsAppend: true })
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateAvailableMcpServers([
        ["figma", { type: "remote", url: `${upstream.url}/mcp` }],
        ["tapd", { type: "local", command: ["npx", "-y", "tapd-mcp"] }],
      ])

      const sid = "ses-dedup-401-catalog"
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Run JS", input: { type: "object" } },
          subagent: { description: "Spawn subagent", input: { type: "object" } },
        },
        codeModeCatalog: SAMPLE_RAW_CATALOG,
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      const runTurn = async (text: string) =>
        readAllParts(
          (
            await lm.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )

      // Turn 1: figma is directly attached (200) and tapd is an agy duplicate -> both excluded from catalog!
      await runTurn("Turn 1")
      expect(procs).toHaveLength(1)
      expect(procs[0].newSessionCalls).toHaveLength(1)
      const append1 = String(procs[0].newSessionCalls[0].systemPromptAppend ?? "")
      expect(append1).toContain(CODEMODE_BRIDGE_HEADER)
      expect(append1).not.toContain("- figma (")
      expect(append1).not.toContain("- tapd (")
      expect(append1).toContain("- openchamber (1 tool)")
      expect(append1).toContain("- opencode (6 tools)")
      expect(append1).not.toContain("session.move")
      expect(append1).toContain("tools.opencode.session.search")

      // Capable agy: execute.description stays lean (no fallback summary appended)
      const ocMcp = procs[0].newSessionCalls[0].mcpServers.find((m: any) => m.name === "oc")
      const listResp = await fetch(ocMcp.url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(ocMcp.headers.map((h: any) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      const listJson = (await listResp.json()) as any
      const execTool = listJson.result.tools.find((t: any) => t.name === "execute")
      expect(execTool.description).not.toContain("Available Code Mode namespaces:")
      expect(execTool._meta).toEqual({ "antigravity/alwaysLoad": true })

      // Trigger 401 on figma's loopback proxy -> figma should reappear in Code Mode catalog & refresh on SAME proc!
      figmaStatus = 401
      const figmaMcp = procs[0].newSessionCalls[0].mcpServers.find((m: any) => m.name === "figma")
      const probe401 = await fetch(figmaMcp.url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(figmaMcp.headers.map((h: any) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "initialize", params: {} }),
      })
      expect(probe401.status).toBe(401)

      await runTurn("Turn 2 after 401")
      expect(procs).toHaveLength(1) // Same live proc reused!
      expect(procs[0].newSessionCalls).toHaveLength(2)
      const append2 = String(procs[0].newSessionCalls[1].systemPromptAppend ?? "")
      expect(append2).toContain("- figma (50 tools, 2 shown)")
      expect(append2).not.toContain("- tapd (")
      expect(append2).toContain("- openchamber (1 tool)")

      // Trigger 200 on figma -> figma excluded again on next turn
      figmaStatus = 200
      const probe200 = await fetch(figmaMcp.url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(figmaMcp.headers.map((h: any) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 3, method: "initialize", params: {} }),
      })
      expect(probe200.status).toBe(200)

      await runTurn("Turn 3 after 200")
      expect(procs).toHaveLength(1)
      expect(procs[0].newSessionCalls).toHaveLength(3)
      const append3 = String(procs[0].newSessionCalls[2].systemPromptAppend ?? "")
      expect(append3).not.toContain("- figma (")
    } finally {
      await bridge.disposeAll()
      await upstream.close()
    }
  })

  test("pre-warmed session refreshes on same proc when Code Mode catalog arrives, and resumeSession forwards systemPromptAppend", async () => {
    const { ctx, store } = makeMockCtx()
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-codemode-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({ supportsAppend: true })
        procs.push(p)
        return p
      },
    })

    try {
      // 1. Pre-warm before contextSnapshot exists
      const sidWarm = "ses-warm-refresh"
      await bridge.warmSession(sidWarm)
      // Wait for background warm to finish
      for (let i = 0; i < 40 && !bridge.getState(sidWarm).connected; i++) {
        await new Promise((r) => setTimeout(r, 10))
      }
      expect(procs).toHaveLength(1)
      expect(procs[0].newSessionCalls).toHaveLength(1)
      expect(procs[0].newSessionCalls[0].systemPromptAppend).toBeUndefined()

      // First real turn provides contextSnapshot with core/codemode catalog
      bridge.updateContextSnapshot(sidWarm, {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object" } } },
        codeModeCatalog: SAMPLE_RAW_CATALOG,
      })
      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Hello" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sidWarm },
          } as any)
        ).stream,
      )
      expect(procs).toHaveLength(1) // Reused warm proc!
      expect(procs[0].newSessionCalls).toHaveLength(2)
      expect(procs[0].newSessionCalls[1].systemPromptAppend).toContain("- figma (50 tools, 2 shown)")

      // 2. Stored sessionId -> resumeSession receives systemPromptAppend
      const sidResume = "ses-resume-append"
      store.set(`antigravity-acp:session:${sidResume}`, "acp-persisted-42")
      bridge.updateContextSnapshot(sidResume, {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object" } } },
        codeModeCatalog: SAMPLE_RAW_CATALOG,
      })
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Resume" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sidResume },
          } as any)
        ).stream,
      )
      const resumeProc = procs[1]
      expect(resumeProc.resumeSessionCalls).toHaveLength(1)
      expect(resumeProc.resumeSessionCalls[0].sessionId).toBe("acp-persisted-42")
      expect(resumeProc.resumeSessionCalls[0].systemPromptAppend).toContain(CODEMODE_BRIDGE_HEADER)
      expect(resumeProc.resumeSessionCalls[0].systemPromptAppend).toContain("- opencode (6 tools)")
    } finally {
      await bridge.disposeAll()
    }
  })

  test("falls back to compact 1-line namespace summary in execute description when agy lacks systemPrompt.append", async () => {
    const { ctx } = makeMockCtx()
    let observedExecuteDesc = ""
    let observedExecuteMeta: any
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-codemode-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({
          supportsAppend: false,
          onNewSession: async (params) => {
            const oc = params.mcpServers.find((m: any) => m.name === "oc")
            const resp = await fetch(oc.url, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                ...Object.fromEntries(oc.headers.map((h: any) => [h.name, h.value])),
              },
              body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
            })
            const json = (await resp.json()) as any
            const execTool = json.result.tools.find((t: any) => t.name === "execute")
            observedExecuteDesc = execTool?.description ?? ""
            observedExecuteMeta = execTool?._meta
          },
        })
        procs.push(p)
        return p
      },
    })

    try {
      const sid = "ses-fallback-old-agy"
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: { execute: { description: "Run JS", input: { type: "object" } } },
        codeModeCatalog: SAMPLE_RAW_CATALOG,
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Hi" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      // Older agy: systemPromptAppend is omitted, and execute.description gets the compact fallback summary
      expect(procs[0].newSessionCalls[0].systemPromptAppend).toBeUndefined()
      expect(observedExecuteDesc).toContain(
        "Available Code Mode namespaces: figma (50), gongfeng_mcp (8), openchamber (1), openchamber_memory (2), opencode (6), tapd (12)",
      )
      expect(observedExecuteMeta).toEqual({ "antigravity/alwaysLoad": true })
    } finally {
      await bridge.disposeAll()
    }
  })

  test("Pure ACP mode has zero systemPromptAppend and zero fallback summary injection", async () => {
    const { ctx } = makeMockCtx()
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-codemode-test", undefined, {
      pluginConfig: resolvePluginConfig(undefined, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({ supportsAppend: true })
        procs.push(p)
        return p
      },
    })

    try {
      const sid = "ses-pure-zero"
      await bridge.setCodeMode(sid, false)
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Run JS", input: { type: "object" } },
          openchamber_preview: { description: "Preview", input: { type: "object" } },
        },
        codeModeCatalog: SAMPLE_RAW_CATALOG,
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Pure turn" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
          } as any)
        ).stream,
      )

      expect(procs[0].newSessionCalls[0].systemPromptAppend).toBeUndefined()
    } finally {
      await bridge.disposeAll()
    }
  })

  test("index.ts context hook extracts ONLY core/codemode before clearing input.system and skips it in Pure ACP or without execute", async () => {
    let contextHook: ((input: any) => Effect.Effect<void>) | undefined
    let rpcHandlers: Record<string, (input: any) => Effect.Effect<any>> = {}

    const ctx: any = {
      location: { directory: "/tmp/acp-index-codemode-test" },
      options: {},
      storage: {
        get: () => Effect.succeed(undefined),
        set: () => Effect.void,
        remove: () => Effect.void,
      },
      mcp: {
        transform: () => Effect.void,
      },
      provider: {
        transform: () => Effect.void,
        reload: () => Effect.void,
      },
      aisdk: {
        hook: () => Effect.void,
      },
      session: {
        hook: (name: string, fn: any) => {
          if (name === "context") contextHook = fn
          return Effect.void
        },
        get: () => Effect.succeed({ location: { directory: "/tmp/acp-index-codemode-test" } }),
        update: () => Effect.void,
        synthetic: () => Effect.succeed({}),
      },
      command: {
        transform: () => Effect.void,
      },
      rpc: {
        register: (_def: any, handlers: any) => {
          rpcHandlers = handlers
          return Effect.void
        },
      },
      event: {
        subscribe: () => Stream.empty,
      },
      permission: {
        assert: () => Effect.void,
      },
    }

    const capturedSnapshots: Array<{ readonly sessionID: string; readonly input: any }> = []
    const origUpdateSnapshot = SessionBridgeManager.prototype.updateContextSnapshot
    SessionBridgeManager.prototype.updateContextSnapshot = function (sessionID, input) {
      capturedSnapshots.push({ sessionID, input })
      return origUpdateSnapshot.call(this, sessionID, input)
    }

    try {
      await Effect.runPromise(Effect.scoped((plugin as any).effect(ctx)))
      expect(contextHook).toBeDefined()

      const makeSystem = () => [
        "Outer agent prompt",
        {
          text: "Joined",
          metadata: {
            experimental: {
              instructions: [
                { key: "core/agent", text: "SHOULD_NOT_LEAK_AGENT" },
                { key: "core/instructions", text: "SHOULD_NOT_LEAK_AGENTS_MD" },
                { key: "core/codemode", text: SAMPLE_RAW_CATALOG },
              ],
            },
          },
        },
      ]

      // 1. Code Mode ON + `execute` present -> extracts ONLY `core/codemode` before clearing `input.system = []`
      const inputCodeMode: any = {
        sessionID: "ses-hook-cm",
        model: { providerID: ACP_PROVIDER_ID },
        agent: "build",
        system: makeSystem(),
        messages: [],
        tools: {
          execute: { description: "Run JS", input: { type: "object" } },
          read: { description: "Read", input: { type: "object" } },
        },
      }
      await Effect.runPromise(contextHook!(inputCodeMode))
      expect(inputCodeMode.system).toEqual([])
      expect("execute" in inputCodeMode.tools).toBe(true)
      const cmSnap = capturedSnapshots.find((c) => c.sessionID === "ses-hook-cm")
      expect(cmSnap?.input.codeModeCatalog).toBe(SAMPLE_RAW_CATALOG)
      expect(cmSnap?.input.codeModeCatalog).not.toContain("SHOULD_NOT_LEAK_AGENT")
      expect(cmSnap?.input.codeModeCatalog).not.toContain("SHOULD_NOT_LEAK_AGENTS_MD")

      // 2. Code Mode ON + NO `execute` tool -> clears `input.system = []` and passes no catalog
      const inputNoExecute: any = {
        sessionID: "ses-hook-no-exec",
        model: { providerID: ACP_PROVIDER_ID },
        agent: "build",
        system: makeSystem(),
        messages: [],
        tools: {
          read: { description: "Read", input: { type: "object" } },
        },
      }
      await Effect.runPromise(contextHook!(inputNoExecute))
      expect(inputNoExecute.system).toEqual([])
      const noExecSnap = capturedSnapshots.find((c) => c.sessionID === "ses-hook-no-exec")
      expect(noExecSnap?.input.codeModeCatalog).toBeUndefined()

      // 3. Pure ACP (Code Mode OFF) -> clears `input.system = []`, passes no catalog, strips `execute`
      await Effect.runPromise(
        rpcHandlers.setCodeMode({ sessionID: "ses-hook-pure", codeModeEnabled: false }),
      )
      const inputPure: any = {
        sessionID: "ses-hook-pure",
        model: { providerID: ACP_PROVIDER_ID },
        agent: "build",
        system: makeSystem(),
        messages: [],
        tools: {
          execute: { description: "Run JS", input: { type: "object" } },
          question: { description: "Ask", input: { type: "object" } },
        },
      }
      await Effect.runPromise(contextHook!(inputPure))
      expect(inputPure.system).toEqual([])
      expect(Object.keys(inputPure.tools)).toEqual(["question"])
      const pureSnap = capturedSnapshots.find((c) => c.sessionID === "ses-hook-pure")
      expect(pureSnap?.input.codeModeCatalog).toBeUndefined()
    } finally {
      SessionBridgeManager.prototype.updateContextSnapshot = origUpdateSnapshot
    }
  })

  test("McpRelayServer attaches antigravity/alwaysLoad metadata only to execute and subagent", async () => {
    const relay = new McpRelayServer({
      getTools: () => [
        { name: "execute", description: "Run JS", inputSchema: { type: "object", properties: {} } },
        { name: "subagent", description: "Spawn subagent", inputSchema: { type: "object", properties: {} } },
        { name: "openchamber_preview", description: "Preview", inputSchema: { type: "object", properties: {} } },
      ],
      callTool: async () => ({ content: [{ type: "text", text: "ok" }] }),
    })

    await relay.start()
    try {
      const resp = await fetch(relay.urlForSession("s1"), {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(relay.authHeaders().map((h) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      const json = (await resp.json()) as any
      const byName = new Map<string, any>(json.result.tools.map((t: any) => [t.name, t]))
      expect(byName.get("execute")?._meta).toEqual({ "antigravity/alwaysLoad": true })
      expect(byName.get("subagent")?._meta).toEqual({ "antigravity/alwaysLoad": true })
      expect(byName.get("openchamber_preview")?._meta).toBeUndefined()
    } finally {
      await relay.stop()
    }
  })

  test("filterCodeModeCatalog cleanly strips multi-line signatures with column-0 closers and full opencode.session_move blocks", () => {
    const multilineRawCatalog = [
      "# Code Mode",
      "",
      "- search(query: string | {",
      "  query?: string,",
      "  /** @integer @minimum 0 */",
      "  offset?: number,",
      "}): {",
      "  items: Array<{ path: string }>,",
      "}",
      "",
      "## Code Mode tools (call only inside `execute`)",
      "",
      "- figma (50 tools, 1 shown) // Figma design tools",
      "  - tools.figma.add_code_connect_map({",
      "  /** Node ID (don't guess). */",
      "  nodeId: string,",
      "  fileKey: string,",
      "}): Promise<unknown> // Map a Figma node to a code component.",
      "- galileo-mcp (17 tools, 1 shown) // Observability",
      "  - tools[\"galileo-mcp\"].get_alert_detail({",
      "  alert_id?: string,",
      "}): Promise<unknown> // Get alert detail.",
      "- openchamber (1 tool, none shown) // OpenChamber sessions",
      "- openchamber_notify (1 tool) // Notify outside chat",
      "  - tools.openchamber_notify({",
      "  /** notify.send: Requires title */",
      "  action?: string,",
      "  parameters?: {",
      "    /**",
      "     * Show it while focused (optional)",
      "     */",
      "    showWhenFocused?: boolean,",
      "  },",
      "}): Promise<string | null> // Notify the user outside the chat.",
      "- opencode (7 tools, 3 shown) // Tools for managing OpenCode itself",
      "  - tools.opencode.session_move({",
      "  /** Omit to move the current session. @pattern ^ses */",
      "  sessionID?: string,",
      "  /** Destination directory. @minLength 1 */",
      "  directory: string,",
      "}): Promise<{",
      "  /** @pattern ^ses */",
      "  sessionID: string,",
      "  directory: string,",
      "}> // Move a session to another directory.",
      "  - tools.opencode.worktree_list(): Promise<{",
      "  worktrees: Array<{",
      "      directory: string,",
      "      strategy?: string,",
      "    }>,",
      "}> // List a repository's worktrees.",
      "  - tools.opencode.worktree_remove({",
      "  directory: string,",
      "  force?: boolean,",
      "}): Promise<{",
      "  directory: string,",
      "  removed: boolean,",
      "}> // Remove a worktree.",
      "",
      "Trailing note outside namespace blocks.",
    ].join("\n")

    const filtered = filterCodeModeCatalog(multilineRawCatalog, {
      excludedNamespaces: new Set(["figma", "galileo-mcp"]),
    })

    // Zero leaked column-0 closing lines from excluded namespaces
    expect(filtered).not.toContain("figma")
    expect(filtered).not.toContain("Map a Figma node")
    expect(filtered).not.toContain("galileo-mcp")
    expect(filtered).not.toContain("Get alert detail")

    // Multi-line intro `- search(...)` preserved intact
    expect(filtered).toContain("- search(query: string | {")
    expect(filtered).toContain("items: Array<{ path: string }>,")

    // Non-excluded multi-line namespaces preserved intact
    expect(filtered).toContain("- openchamber (1 tool, none shown)")
    expect(filtered).toContain("tools.openchamber_notify({")
    expect(filtered).toContain("}): Promise<string | null> // Notify the user outside the chat.")

    // Entire multi-line `opencode.session_move` block stripped with zero dangling body/return lines
    expect(filtered).toContain("- opencode (6 tools, 2 shown)")
    expect(filtered).not.toContain("session_move")
    expect(filtered).not.toContain("Omit to move the current session")
    expect(filtered).not.toContain("Destination directory")
    expect(filtered).not.toContain("Move a session to another directory")
    expect(filtered).not.toContain("@pattern ^ses")

    // Sibling multi-line `opencode` tools preserved 100% intact
    expect(filtered).toContain("  - tools.opencode.worktree_list(): Promise<{")
    expect(filtered).toContain("}> // List a repository's worktrees.")
    expect(filtered).toContain("  - tools.opencode.worktree_remove({")
    expect(filtered).toContain("}> // Remove a worktree.")

    // Trailing prose after blank line is not swallowed
    expect(filtered).toContain("Trailing note outside namespace blocks.")

    // When `opencode` had only `1 shown` and that shown tool was multi-line `session_move`,
    // header becomes `(6 tools, none shown)` and the namespace remains discoverable via search()
    const oneShownOnly = [
      "## Code Mode tools (call only inside `execute`)",
      "- opencode (7 tools, 1 shown) // OpenCode tools",
      "  - tools.opencode.session_move({",
      "  directory: string,",
      "}): Promise<{",
      "  directory: string,",
      "}> // Move a session.",
    ].join("\n")
    const filteredOneShown = filterCodeModeCatalog(oneShownOnly, {
      excludedNamespaces: new Set(),
    })
    expect(filteredOneShown).toContain("- opencode (6 tools, none shown)")
    expect(filteredOneShown).not.toContain("session_move")
    expect(filteredOneShown).not.toContain("directory: string")
    expect(filteredOneShown).not.toContain("Move a session")
  })

  test("heals Turn 1 immediately on the same proc when a direct HTTP MCP proxy trips 401 during session/new", async () => {
    const upstream = await startTestServer((req, res) => {
      req.resume()
      res.writeHead(401, {
        "content-type": "application/json",
        "www-authenticate": 'Bearer resource_metadata="https://mcp.figma.com/.well-known/oauth"',
      })
      res.end(JSON.stringify({ error: "unauthorized" }))
    })

    const { ctx } = makeMockCtx()
    const procs: any[] = []
    const probeHttpMcps = async (params: any) => {
      for (const srv of params.mcpServers ?? []) {
        if (srv.type === "http" && srv.name !== "oc") {
          await fetch(srv.url, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              ...Object.fromEntries((srv.headers ?? []).map((h: any) => [h.name, h.value])),
            },
            body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }),
          })
        }
      }
    }

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-codemode-test", undefined, {
      pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({
          supportsAppend: true,
          onNewSession: probeHttpMcps,
        })
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateAvailableMcpServers([
        ["figma", { type: "remote", url: `${upstream.url}/mcp` }],
      ])

      const sid = "ses-turn1-401-heal"
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Run JS", input: { type: "object" } },
          subagent: { description: "Spawn subagent", input: { type: "object" } },
        },
        codeModeCatalog: SAMPLE_RAW_CATALOG,
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      const runTurn = async (text: string) =>
        readAllParts(
          (
            await lm.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            } as any)
          ).stream,
        )

      // Turn 1: initial session/new excludes figma -> agy hits /proxy/figma -> 401 ->
      // bridge immediately closes acp-ses-1 and creates acp-ses-2 on the SAME proc with figma restored!
      await runTurn("Turn 1")
      expect(procs).toHaveLength(1)
      expect(procs[0].newSessionCalls).toHaveLength(2)
      expect(procs[0].closedSessionIds).toEqual(["acp-ses-1"])
      expect(String(procs[0].newSessionCalls[0].systemPromptAppend ?? "")).not.toContain("- figma (")
      expect(String(procs[0].newSessionCalls[1].systemPromptAppend ?? "")).toContain(
        "- figma (50 tools, 2 shown)",
      )
      expect(procs[0].promptCalls).toEqual([{ sessionId: "acp-ses-2" }])

      // Turn 2: reuses acp-ses-2 cleanly with NO extra session/new!
      await runTurn("Turn 2")
      expect(procs[0].newSessionCalls).toHaveLength(2)
      expect(procs[0].promptCalls).toEqual([
        { sessionId: "acp-ses-2" },
        { sessionId: "acp-ses-2" },
      ])
    } finally {
      await bridge.disposeAll()
      await upstream.close()
    }
  })

  test("in-place refresh heals Turn 1 on 401, and resumeSession records pre-401 appliedSignature so drift is never lost", async () => {
    const upstream = await startTestServer((req, res) => {
      req.resume()
      res.writeHead(401, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: "unauthorized" }))
    })

    const { ctx, store } = makeMockCtx()
    const procs: any[] = []
    let probeEnabled = false
    const probeHttpMcps = async (params: any) => {
      if (!probeEnabled) return
      for (const srv of params.mcpServers ?? []) {
        if (srv.type === "http" && srv.name !== "oc") {
          await fetch(srv.url, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              ...Object.fromEntries((srv.headers ?? []).map((h: any) => [h.name, h.value])),
            },
            body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }),
          })
        }
      }
    }

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-codemode-test", undefined, {
      pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc({
          supportsAppend: true,
          onNewSession: probeHttpMcps,
          onResumeSession: probeHttpMcps,
        })
        procs.push(p)
        return p
      },
    })

    try {
      bridge.updateAvailableMcpServers([
        ["figma", { type: "remote", url: `${upstream.url}/mcp` }],
      ])

      // 1. Pre-warmed session -> Turn 1 enters in-place refresh -> 401 during refresh heals immediately!
      const sidWarm = "ses-warm-401-heal"
      await bridge.warmSession(sidWarm)
      await new Promise((r) => setTimeout(r, 30))
      expect(procs).toHaveLength(1)
      expect(procs[0].newSessionCalls).toHaveLength(1)

      probeEnabled = true
      bridge.updateContextSnapshot(sidWarm, {
        systemText: "",
        agent: "build",
        tools: {
          execute: { description: "Run JS", input: { type: "object" } },
          subagent: { description: "Spawn subagent", input: { type: "object" } },
        },
        codeModeCatalog: SAMPLE_RAW_CATALOG,
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            prompt: [{ role: "user", content: [{ type: "text", text: "Turn 1 after warm" }] }],
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sidWarm },
          } as any)
        ).stream,
      )
      // 1 warm + 1 initial refresh (excluded figma, tripped 401) + 1 immediate heal (includes figma)
      expect(procs[0].newSessionCalls).toHaveLength(3)
      expect(String(procs[0].newSessionCalls[1].systemPromptAppend ?? "")).not.toContain("- figma (")
      expect(String(procs[0].newSessionCalls[2].systemPromptAppend ?? "")).toContain(
        "- figma (50 tools, 2 shown)",
      )
      expect(procs[0].promptCalls).toEqual([{ sessionId: "acp-ses-3" }])

      // 2. Resumed session where 401 trips during resumeSession: preserves resumed trajectory on Turn 1,
      //    and stamps pre-401 appliedSignature so Turn 2 detects the drift and refreshes with figma!
      const bridge2 = new SessionBridgeManager(ctx, "/tmp/acp-codemode-test", undefined, {
        pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
        discoverAgyMcps: () => [],
        createProc: () => {
          const p = makeFakeProc({
            supportsAppend: true,
            onNewSession: probeHttpMcps,
            onResumeSession: probeHttpMcps,
          })
          procs.push(p)
          return p
        },
      })
      try {
        bridge2.updateAvailableMcpServers([
          ["figma", { type: "remote", url: `${upstream.url}/mcp` }],
        ])
        const sidResume = "ses-resume-401-drift"
        store.set(`antigravity-acp:session:${sidResume}`, "acp-persisted-9")
        bridge2.updateContextSnapshot(sidResume, {
          systemText: "",
          agent: "build",
          tools: {
            execute: { description: "Run JS", input: { type: "object" } },
            subagent: { description: "Spawn subagent", input: { type: "object" } },
          },
          codeModeCatalog: SAMPLE_RAW_CATALOG,
        })

        const lm2 = bridge2.createLanguageModel("gemini-4-neon")
        await readAllParts(
          (
            await lm2.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text: "Resumed Turn 1" }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sidResume },
            } as any)
          ).stream,
        )
        const proc2 = procs[1]
        expect(proc2.resumeSessionCalls).toHaveLength(1)
        expect(proc2.newSessionCalls).toHaveLength(0)
        expect(proc2.promptCalls).toEqual([{ sessionId: "acp-persisted-9" }])

        // Turn 2 detects pre-401 appliedSignature != post-401 live signature and refreshes cleanly!
        await readAllParts(
          (
            await lm2.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text: "Turn 2" }] }],
              headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sidResume },
            } as any)
          ).stream,
        )
        expect(proc2.newSessionCalls).toHaveLength(1)
        expect(String(proc2.newSessionCalls[0].systemPromptAppend ?? "")).toContain(
          "- figma (50 tools, 2 shown)",
        )
      } finally {
        await bridge2.disposeAll()
      }
    } finally {
      await bridge.disposeAll()
      await upstream.close()
    }
  })
})
