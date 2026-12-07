import { describe, expect, test } from "bun:test"
import { Effect, Queue, Scope, Stream } from "effect"
import type { AcpProcessOptions, AcpSessionUpdate } from "../src/acp-client.js"
import { resolvePluginConfig } from "../src/config.js"
import {
  ACP_PROVIDER_ID,
  AntigravityAcpAuxiliaryDisabledError,
  isNonRetryableAcpError,
  OPENCODE_TOOL_MEDIA_PLACEHOLDER,
  OPENCODE_TOOL_MEDIA_USER_PREFIX,
  TEXT_ONLY_HANDOFF_HEADER,
  buildTextOnlyHandoffPromptBlocks,
  buildThinAcpPromptBlocks,
  extractToolResultsFromPrompt,
  hasTrailingUserMessageAfterToolResults,
  isSyntheticToolResultMediaMessage,
} from "../src/history-sanitizer.js"
import pluginDef, { ACP_NOTICE_METADATA_SOURCE } from "../src/index.js"
import { SessionBridgeManager } from "../src/session-bridge.js"

const SAMPLE_PNG_BYTES = new Uint8Array([
  137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0,
  0, 0, 144, 119, 83, 222,
])
const SAMPLE_PNG_B64 = Buffer.from(SAMPLE_PNG_BYTES).toString("base64")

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

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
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

function makeFakeProc(opts?: {
  readonly cwd?: string
  readonly dangerouslySkipPermissions?: boolean
  readonly resumeSucceeds?: boolean
  readonly onPrompt?: (
    sessionId: string,
    blocks: readonly any[],
    proc: any,
    emit: (upd: AcpSessionUpdate) => void,
  ) => Promise<any>
  readonly onUpdate?: (sid: string, upd: AcpSessionUpdate) => void
}) {
  let seq = 0
  const state = {
    cwd: opts?.cwd ?? "/tmp/repo",
    dangerouslySkipPermissions: opts?.dangerouslySkipPermissions ?? false,
    newSessionCalls: [] as Array<{ cwd: string; mcpServers: readonly any[] }>,
    resumeSessionCalls: [] as Array<{ sessionId: string; cwd: string; mcpServers: readonly any[] }>,
    promptCalls: [] as Array<{ sessionId: string; blocks: readonly any[] }>,
    cancelCalls: [] as string[],
    closeSessionCalls: [] as string[],
    disposed: false,
  }

  const proc: any = {
    isClosed: false,
    state,
    supportsSystemPromptAppend: () => true,
    agentCapabilities: { _meta: { antigravity: { systemPrompt: { append: true } } } },
    initialize: async () => ({ agentCapabilities: proc.agentCapabilities }),
    authenticate: async () => ({}),
    newSession: async (params: any) => {
      state.newSessionCalls.push({ cwd: params.cwd, mcpServers: params.mcpServers ?? [] })
      return { sessionId: `acp-sess-${++seq}` }
    },
    resumeSession: async (params: any) => {
      state.resumeSessionCalls.push({
        sessionId: params.sessionId,
        cwd: params.cwd,
        mcpServers: params.mcpServers ?? [],
      })
      if (opts?.resumeSucceeds) {
        return { sessionId: params.sessionId }
      }
      throw new Error("resume unsupported in mock")
    },
    setModel: async () => {},
    setMode: async () => {},
    setConfigOption: async () => {},
    prompt: async (sessionId: string, blocks: readonly any[]) => {
      state.promptCalls.push({ sessionId, blocks })
      if (opts?.onPrompt) {
        return await opts.onPrompt(sessionId, blocks, proc, (upd) => {
          opts.onUpdate?.(sessionId, upd)
        })
      }
      opts?.onUpdate?.(sessionId, {
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "ok" },
      })
      return { stopReason: "end_turn", usage: { inputTokens: 10, outputTokens: 5 } }
    },
    cancel: async (sessionId: string) => {
      state.cancelCalls.push(sessionId)
    },
    notifyCancel: (sessionId: string) => {
      state.cancelCalls.push(sessionId)
    },
    closeSession: async (sessionId: string) => {
      state.closeSessionCalls.push(sessionId)
    },
    dispose: async () => {
      proc.isClosed = true
      state.disposed = true
    },
  }
  return proc
}

function makeMockCtx(opts?: {
  readonly directory?: string
  readonly sessionInfos?: Map<string, { location?: { directory: string }; parentID?: string }>
}) {
  const defaultDir = opts?.directory ?? "/tmp/acp-v2-test"
  const storage = new Map<string, any>()
  const sessionInfos = opts?.sessionInfos ?? new Map()
  const hooks = new Map<string, Array<(input: any) => any>>()
  const eventSubscribers: Array<{
    readonly types: readonly string[]
    readonly emit: (evt: any) => void
  }> = []

  const ctx: any = {
    location: { directory: defaultDir },
    options: {},
    storage: {
      get: (k: string) => Effect.sync(() => storage.get(k)),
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
      get: ({ sessionID }: { sessionID: string }) =>
        Effect.sync(
          () => sessionInfos.get(sessionID) ?? { location: { directory: defaultDir } },
        ),
      update: () => Effect.void,
      synthetic: () => Effect.succeed({}),
      hook: (name: string, fn: (input: any) => any) =>
        Effect.sync(() => {
          const list = hooks.get(name) ?? []
          list.push(fn)
          hooks.set(name, list)
          return { dispose: Effect.void }
        }),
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
    mcp: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
    },
    command: {
      transform: () => Effect.sync(() => ({ dispose: Effect.void })),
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
  }

  return {
    ctx,
    storage,
    sessionInfos,
    hooks,
    eventSubscribers,
    emitEvent(evt: any) {
      for (const sub of eventSubscribers) {
        sub.emit(evt)
      }
    },
  }
}

describe("Item 4: oc relay tool-result image passthrough & steer guard", () => {
  test("recognizes OpenCode synthetic tool-result media carrier and prevents false steer", () => {
    const expected = new Set(["call-img-1"])
    const syntheticMediaUser = {
      role: "user" as const,
      content: [
        { type: "text" as const, text: OPENCODE_TOOL_MEDIA_USER_PREFIX },
        {
          type: "file" as const,
          mediaType: "image/png",
          data: SAMPLE_PNG_BYTES,
          filename: "screenshot.png",
        },
      ],
    }

    expect(isSyntheticToolResultMediaMessage(syntheticMediaUser)).toBe(true)

    // Case A: image-only tool result with OpenCode placeholder
    const promptPlaceholder: any = [
      { role: "user", content: [{ type: "text", text: "Take a screenshot" }] },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-img-1",
            toolName: "execute",
            output: { type: "text", value: OPENCODE_TOOL_MEDIA_PLACEHOLDER },
          },
        ],
      },
      syntheticMediaUser,
    ]

    expect(hasTrailingUserMessageAfterToolResults(promptPlaceholder, expected)).toBe(false)
    const extracted = extractToolResultsFromPrompt(promptPlaceholder, expected)
    const res = extracted.get("call-img-1")!
    expect(res.isError).toBe(false)
    expect(res.content).toEqual([
      { type: "image", data: SAMPLE_PNG_B64, mimeType: "image/png" },
    ])

    // Case B: text + image tool result (no placeholder text)
    const promptTextAndImage: any = [
      { role: "user", content: [{ type: "text", text: "Inspect page" }] },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-img-1",
            toolName: "execute",
            output: {
              type: "content",
              value: [{ type: "text", text: "Captured viewport 1280x720" }],
            },
          },
        ],
      },
      syntheticMediaUser,
    ]

    expect(hasTrailingUserMessageAfterToolResults(promptTextAndImage, expected)).toBe(false)
    const extractedB = extractToolResultsFromPrompt(promptTextAndImage, expected)
    expect(extractedB.get("call-img-1")?.content).toEqual([
      { type: "text", text: "Captured viewport 1280x720" },
      { type: "image", data: SAMPLE_PNG_B64, mimeType: "image/png" },
    ])

    // Case C: two image-only tool results in the SAME role:"tool" message keep exact 1-to-1 order
    const SECOND_PNG_BYTES = new Uint8Array([...SAMPLE_PNG_BYTES.slice(0, -1), 223])
    const SECOND_PNG_B64 = Buffer.from(SECOND_PNG_BYTES).toString("base64")
    const promptTwoSameMsg: any = [
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-a",
            toolName: "execute",
            output: { type: "text", value: OPENCODE_TOOL_MEDIA_PLACEHOLDER },
          },
          {
            type: "tool-result",
            toolCallId: "call-b",
            toolName: "execute",
            output: { type: "text", value: OPENCODE_TOOL_MEDIA_PLACEHOLDER },
          },
        ],
      },
      {
        role: "user",
        content: [
          { type: "text", text: OPENCODE_TOOL_MEDIA_USER_PREFIX },
          { type: "file", mediaType: "image/png", data: SAMPLE_PNG_BYTES },
          { type: "file", mediaType: "image/png", data: SECOND_PNG_BYTES },
        ],
      },
    ]
    const extractedC = extractToolResultsFromPrompt(
      promptTwoSameMsg,
      new Set(["call-a", "call-b"]),
    )
    expect(extractedC.get("call-a")?.content).toEqual([
      { type: "image", data: SAMPLE_PNG_B64, mimeType: "image/png" },
    ])
    expect(extractedC.get("call-b")?.content).toEqual([
      { type: "image", data: SECOND_PNG_B64, mimeType: "image/png" },
    ])

    // Case D: 2 image-only tool results with 3 images total -> target gets all 3,
    // sibling placeholder is rewritten so it never claims a following user message.
    const promptMismatchCounts: any = [
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-x",
            toolName: "execute",
            output: { type: "text", value: OPENCODE_TOOL_MEDIA_PLACEHOLDER },
          },
          {
            type: "tool-result",
            toolCallId: "call-y",
            toolName: "execute",
            output: { type: "text", value: OPENCODE_TOOL_MEDIA_PLACEHOLDER },
          },
        ],
      },
      {
        role: "user",
        content: [
          { type: "text", text: OPENCODE_TOOL_MEDIA_USER_PREFIX },
          { type: "file", mediaType: "image/png", data: SAMPLE_PNG_BYTES },
          { type: "file", mediaType: "image/png", data: SECOND_PNG_BYTES },
          { type: "file", mediaType: "image/png", data: SAMPLE_PNG_BYTES },
        ],
      },
    ]
    const extractedD = extractToolResultsFromPrompt(
      promptMismatchCounts,
      new Set(["call-x", "call-y"]),
    )
    expect(extractedD.get("call-x")?.content).toEqual([
      { type: "text", text: "Media attached in sibling tool result." },
    ])
    expect(extractedD.get("call-y")?.content.length).toBe(3)
  })

  test("handles non-image PDF attachments, inline image-data, real steer after media, and manual user image steer", () => {
    const expected = new Set(["call-1"])

    // PDF attachment falls back to text label without triggering steer
    const pdfPrompt: any = [
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-1",
            toolName: "execute",
            output: { type: "text", value: OPENCODE_TOOL_MEDIA_PLACEHOLDER },
          },
        ],
      },
      {
        role: "user",
        content: [
          { type: "text", text: OPENCODE_TOOL_MEDIA_USER_PREFIX },
          {
            type: "file",
            mediaType: "application/pdf",
            data: new Uint8Array([37, 80, 68, 70]),
            filename: "report.pdf",
          },
        ],
      },
    ]
    expect(hasTrailingUserMessageAfterToolResults(pdfPrompt, expected)).toBe(false)
    expect(extractToolResultsFromPrompt(pdfPrompt, expected).get("call-1")?.content).toEqual([
      { type: "text", text: "[Attached file: report.pdf (application/pdf)]" },
    ])

    // Direct inline image-data inside tool-result output.type === "content"
    const directInlinePrompt: any = [
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-1",
            toolName: "execute",
            output: {
              type: "content",
              value: [
                { type: "text", text: "Inline swatch" },
                { type: "image-data", data: SAMPLE_PNG_B64, mediaType: "image/png" },
              ],
            },
          },
        ],
      },
    ]
    expect(extractToolResultsFromPrompt(directInlinePrompt, expected).get("call-1")?.content).toEqual([
      { type: "text", text: "Inline swatch" },
      { type: "image", data: SAMPLE_PNG_B64, mimeType: "image/png" },
    ])

    // Real user steer AFTER synthetic tool-result media message MUST still trigger steer,
    // AND buildThinAcpPromptBlocks must skip the synthetic media carrier so only the steer is sent.
    const steeredAfterMedia: any = [
      { role: "user", content: [{ type: "text", text: "Open page" }] },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-1",
            toolName: "execute",
            output: { type: "text", value: OPENCODE_TOOL_MEDIA_PLACEHOLDER },
          },
        ],
      },
      {
        role: "user",
        content: [
          { type: "text", text: OPENCODE_TOOL_MEDIA_USER_PREFIX },
          { type: "file", mediaType: "image/png", data: SAMPLE_PNG_BYTES },
        ],
      },
      { role: "user", content: [{ type: "text", text: "Actually stop and switch branch" }] },
    ]
    expect(hasTrailingUserMessageAfterToolResults(steeredAfterMedia, expected)).toBe(true)
    expect(extractToolResultsFromPrompt(steeredAfterMedia, expected).get("call-1")?.content).toEqual([
      { type: "image", data: SAMPLE_PNG_B64, mimeType: "image/png" },
    ])
    expect(buildThinAcpPromptBlocks(steeredAfterMedia)).toEqual([
      { type: "text", text: "Actually stop and switch branch" },
    ])

    // Manual user image message (without OpenCode synthetic prefix) MUST trigger steer
    const manualImageSteer: any = [
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-1",
            toolName: "execute",
            output: { type: "text", value: "done" },
          },
        ],
      },
      {
        role: "user",
        content: [{ type: "file", mediaType: "image/png", data: SAMPLE_PNG_BYTES }],
      },
    ]
    expect(isSyntheticToolResultMediaMessage(manualImageSteer[1])).toBe(false)
    expect(hasTrailingUserMessageAfterToolResults(manualImageSteer, expected)).toBe(true)

    // Historical handoff skips synthetic tool-result media carrier lines
    const handoffBlocks = buildTextOnlyHandoffPromptBlocks([
      { role: "user", content: [{ type: "text", text: "Check screenshot" }] },
      {
        role: "assistant",
        content: [{ type: "text", text: "Taking screenshot now." }],
      },
      {
        role: "user",
        content: [
          { type: "text", text: OPENCODE_TOOL_MEDIA_USER_PREFIX },
          { type: "file", mediaType: "image/png", data: SAMPLE_PNG_BYTES },
        ],
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "Looks good." }],
      },
      { role: "user", content: [{ type: "text", text: "Now summarize" }] },
    ] as any)
    expect(handoffBlocks[0]?.type).toBe("text")
    const histText = (handoffBlocks[0] as any).text
    expect(histText).toContain(TEXT_ONLY_HANDOFF_HEADER)
    expect(histText).not.toContain(OPENCODE_TOOL_MEDIA_USER_PREFIX)
  })

  test("end-to-end oc MCP relay returns image content blocks without cancelling the active turn", async () => {
    const { ctx } = makeMockCtx()
    let relayUrl = ""
    let relayAuth = ""
    let mcpResponseJson: any
    let activeProc: any

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-v2-test", resolvePluginConfig(undefined, {}), {
      discoverAgyMcps: () => [],
      createProc: (procOpts: AcpProcessOptions) => {
        activeProc = makeFakeProc({
          cwd: procOpts.cwd,
          onUpdate: procOpts.onUpdate,
          onPrompt: async (sessionId, _blocks, _p, emit) => {
            // Simulate agy calling the `oc` MCP relay `execute` tool over HTTP
            const res = await fetch(relayUrl, {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                Authorization: relayAuth,
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 42,
                method: "tools/call",
                params: { name: "execute", arguments: { code: "return screenshot()" } },
              }),
            })
            mcpResponseJson = await res.json()
            emit({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Saw red swatch." },
            })
            return { stopReason: "end_turn" }
          },
        })
        const origNew = activeProc.newSession
        activeProc.newSession = async (params: any) => {
          const oc = (params.mcpServers ?? []).find((s: any) => s.name === "oc")
          relayUrl = oc?.url ?? ""
          relayAuth = oc?.headers?.find((h: any) => h.name === "Authorization")?.value ?? ""
          return origNew(params)
        }
        return activeProc
      },
    })

    const sid = "ses-mcp-image-e2e"
    bridge.updateContextSnapshot(sid, {
      systemText: "",
      agent: "build",
      tools: {
        execute: {
          description: "Run Code Mode script",
          input: { type: "object", properties: { code: { type: "string" } } },
        },
      },
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const step1 = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Take screenshot" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
    } as any)
    const parts1 = await readAllParts(step1.stream)
    const toolCallPart = parts1.find((p) => p.type === "tool-call")
    expect(toolCallPart).toBeDefined()
    expect(toolCallPart.toolName).toBe("execute")

    // Step 2: OpenCode delivers tool-result + synthetic media user message
    const step2 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Take screenshot" }] },
        {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              toolCallId: toolCallPart.toolCallId,
              toolName: "execute",
              input: { code: "return screenshot()" },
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
              output: {
                type: "content",
                value: [{ type: "text", text: "Screenshot captured" }],
              },
            },
          ],
        },
        {
          role: "user",
          content: [
            { type: "text", text: OPENCODE_TOOL_MEDIA_USER_PREFIX },
            {
              type: "file",
              mediaType: "image/png",
              data: `data:image/png;base64,${SAMPLE_PNG_B64}`,
              filename: "shot.png",
            },
          ],
        },
      ],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
    } as any)
    const parts2 = await readAllParts(step2.stream)
    const finalText = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("")

    expect(finalText).toBe("Saw red swatch.")
    // Must NOT have triggered a false steer cancellation!
    expect(activeProc.state.cancelCalls).toEqual([])
    expect(activeProc.state.promptCalls.length).toBe(1)
    expect(mcpResponseJson?.result?.isError).toBe(false)
    expect(mcpResponseJson?.result?.content).toEqual([
      { type: "text", text: "Screenshot captured" },
      { type: "image", data: SAMPLE_PNG_B64, mimeType: "image/png" },
    ])

    await bridge.disposeAll()
  })
})

describe("Item 1 & 2: session.revert.committed and session.moved lifecycle alignment", () => {
  test("handleSessionRevert soft-resets live session (keeps proc), clears storage, and hands off post-revert history", async () => {
    const { ctx, storage } = makeMockCtx()
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/repo", resolvePluginConfig(undefined, {}), {
      discoverAgyMcps: () => [],
      createProc: (procOpts) => {
        const p = makeFakeProc({ cwd: procOpts.cwd, onUpdate: procOpts.onUpdate })
        procs.push(p)
        return p
      },
    })

    const sid = "ses-revert-live"
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const r1 = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Turn 1" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
    } as any)
    await readAllParts(r1.stream)

    expect(procs.length).toBe(1)
    expect(storage.get(`antigravity-acp:session:${sid}`)).toBe("acp-sess-1")

    await bridge.handleSessionRevert(sid)

    // Live proc kept (no respawn), old ACP session closed, persisted id cleared
    expect(procs[0].state.disposed).toBe(false)
    expect(procs[0].state.closeSessionCalls).toEqual(["acp-sess-1"])
    expect(storage.has(`antigravity-acp:session:${sid}`)).toBe(false)

    // Next turn creates a fresh ACP session on the SAME proc with plain-text handoff
    const r2 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Turn 1" }] },
        {
          role: "assistant",
          content: [{ type: "text", text: "Reply 1" }],
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        },
        { role: "user", content: [{ type: "text", text: "Turn 2 after revert" }] },
      ],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
    } as any)
    await readAllParts(r2.stream)

    expect(procs.length).toBe(1)
    expect(procs[0].state.newSessionCalls.length).toBe(2)
    expect(storage.get(`antigravity-acp:session:${sid}`)).toBe("acp-sess-2")
    const secondPrompt = procs[0].state.promptCalls[1]
    expect(secondPrompt.sessionId).toBe("acp-sess-2")
    expect(secondPrompt.blocks[0].text).toContain(TEXT_ONLY_HANDOFF_HEADER)
    expect(secondPrompt.blocks[0].text).toContain("[Historical user]: Turn 1")
    expect(secondPrompt.blocks[1].text).toBe("Turn 2 after revert")

    // Cold session (only persisted in storage) also clears storage on revert
    storage.set("antigravity-acp:session:ses-cold-revert", "acp-old-99")
    await bridge.handleSessionRevert("ses-cold-revert")
    expect(storage.has("antigravity-acp:session:ses-cold-revert")).toBe(false)

    await bridge.disposeAll()
  })

  test("handleSessionMoved respawns proc in new worktree directory and ignores same-dir moves", async () => {
    const sessionInfos = new Map<string, { location: { directory: string } }>([
      ["ses-move", { location: { directory: "/tmp/repo-main" } }],
    ])
    const { ctx, storage } = makeMockCtx({ directory: "/tmp/repo-main", sessionInfos })
    const procs: any[] = []
    const bridge = new SessionBridgeManager(
      ctx,
      "/tmp/repo-main",
      resolvePluginConfig(undefined, {}),
      {
        discoverAgyMcps: () => [],
        createProc: (procOpts) => {
          const p = makeFakeProc({ cwd: procOpts.cwd, onUpdate: procOpts.onUpdate })
          procs.push(p)
          return p
        },
      },
    )

    const sid = "ses-move"
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const r1 = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Init in main" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
    } as any)
    await readAllParts(r1.stream)
    expect(procs.length).toBe(1)
    expect(procs[0].state.cwd).toBe("/tmp/repo-main")

    // Same directory move is a no-op
    await bridge.handleSessionMoved(sid, "/tmp/repo-main")
    expect(procs[0].state.disposed).toBe(false)
    expect(storage.get(`antigravity-acp:session:${sid}`)).toBe("acp-sess-1")

    // Move to worktree directory: disposes old proc & clears storage
    sessionInfos.set(sid, { location: { directory: "/tmp/repo-wt-1" } })
    await bridge.handleSessionMoved(sid, "/tmp/repo-wt-1")
    expect(procs[0].state.disposed).toBe(true)
    expect(storage.has(`antigravity-acp:session:${sid}`)).toBe(false)

    // Next turn spawns new proc in worktree directory with handoff
    const r2 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Init in main" }] },
        {
          role: "assistant",
          content: [{ type: "text", text: "Done in main" }],
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        },
        { role: "user", content: [{ type: "text", text: "Continue in worktree" }] },
      ],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
    } as any)
    await readAllParts(r2.stream)

    expect(procs.length).toBe(2)
    expect(procs[1].state.cwd).toBe("/tmp/repo-wt-1")
    expect(procs[1].state.newSessionCalls[0].cwd).toBe("/tmp/repo-wt-1")
    expect(procs[1].state.promptCalls[0].blocks[0].text).toContain(TEXT_ONLY_HANDOFF_HEADER)
    expect(procs[1].state.promptCalls[0].blocks[1].text).toBe("Continue in worktree")

    // Cold session moved also drops stale storage
    storage.set("antigravity-acp:session:ses-cold-move", "acp-stale")
    await bridge.handleSessionMoved("ses-cold-move", "/tmp/repo-wt-2")
    expect(storage.has("antigravity-acp:session:ses-cold-move")).toBe(false)

    await bridge.disposeAll()
  })
})

describe("Item 5: child-session idle & archived proc reclamation", () => {
  test("handleSessionIdle parks child session proc while preserving persisted acpSessionId for resume", async () => {
    const sessionInfos = new Map<string, { location: { directory: string }; parentID?: string }>([
      ["ses-child", { location: { directory: "/tmp/repo" }, parentID: "ses-parent" }],
      ["ses-main", { location: { directory: "/tmp/repo" } }],
    ])
    const { ctx, storage } = makeMockCtx({ directory: "/tmp/repo", sessionInfos })
    const procs: any[] = []
    const bridge = new SessionBridgeManager(ctx, "/tmp/repo", resolvePluginConfig(undefined, {}), {
      discoverAgyMcps: () => [],
      createProc: (procOpts) => {
        const p = makeFakeProc({
          cwd: procOpts.cwd,
          onUpdate: procOpts.onUpdate,
          resumeSucceeds: true,
        })
        procs.push(p)
        return p
      },
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    // Run a turn on child session and on main session
    await readAllParts(
      (
        await lm.doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "Subtask" }] }],
          headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-child" },
        } as any)
      ).stream,
    )
    await readAllParts(
      (
        await lm.doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "Main task" }] }],
          headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-main" },
        } as any)
      ).stream,
    )
    expect(procs.length).toBe(2)

    // Background still running -> do NOT park child
    await bridge.handleSessionIdle("ses-child", [{ kind: "shell", sessionID: "ses-child", shellID: "sh1", command: "npm test" }])
    expect(procs[0].state.disposed).toBe(false)

    // Main session (no parentID) -> do NOT park on idle
    await bridge.handleSessionIdle("ses-main", [])
    expect(procs[1].state.disposed).toBe(false)

    // Child session with empty background -> park proc, keep acpSessionId in storage
    await bridge.handleSessionIdle("ses-child", [])
    expect(procs[0].state.disposed).toBe(true)
    expect(procs[0].state.closeSessionCalls).toEqual([])
    expect(storage.get("antigravity-acp:session:ses-child")).toBe("acp-sess-1")
    expect(bridge.getState("ses-child").connected).toBe(false)

    // Sending another turn to the parked child seamlessly resumes the persisted ACP session
    await readAllParts(
      (
        await lm.doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "Follow-up" }] }],
          headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": "ses-child" },
        } as any)
      ).stream,
    )
    expect(procs.length).toBe(3)
    expect(procs[2].state.resumeSessionCalls.length).toBe(1)
    expect(procs[2].state.resumeSessionCalls[0].sessionId).toBe("acp-sess-1")

    // Archiving main session parks its proc while preserving persisted acpSessionId
    await bridge.handleSessionArchived("ses-main")
    expect(procs[1].state.disposed).toBe(true)
    expect(procs[1].state.closeSessionCalls).toEqual([])
    expect(storage.get("antigravity-acp:session:ses-main")).toBe("acp-sess-1")

    await bridge.disposeAll()
  })

  test("parkSessionProc serializes with concurrent doStream via resetLock until old proc.dispose finishes", async () => {
    const { ctx } = makeMockCtx({ directory: "/tmp/repo-park-race" })
    const disposeGate = deferred<void>()
    const events: string[] = []
    let procIndex = 0

    const bridge = new SessionBridgeManager(
      ctx,
      "/tmp/repo-park-race",
      resolvePluginConfig(undefined, {}),
      {
        discoverAgyMcps: () => [],
        createProc: (procOpts) => {
          const idx = ++procIndex
          events.push(`spawn-${idx}`)
          const p = makeFakeProc({
            cwd: procOpts.cwd,
            onUpdate: procOpts.onUpdate,
            resumeSucceeds: true,
          })
          if (idx === 1) {
            p.dispose = async () => {
              events.push("dispose-1-start")
              await disposeGate.promise
              p.isClosed = true
              p.state.disposed = true
              events.push("dispose-1-end")
            }
          }
          return p
        },
      },
    )

    const sid = "ses-park-race"
    const lm = bridge.createLanguageModel("gemini-4-neon")
    await readAllParts(
      (
        await lm.doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "Turn 1" }] }],
          headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
        } as any)
      ).stream,
    )

    // Start parking proc 1 (blocks on disposeGate)
    const parkPromise = bridge.parkSessionProc(sid)
    await waitUntil(() => events.includes("dispose-1-start"))

    // Start Turn 2 while proc 1 is still mid-dispose: MUST wait for dispose-1-end before spawn-2!
    const turn2Promise = lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Turn 2" }] }],
      headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
    } as any)
    await new Promise((r) => setTimeout(r, 20))
    expect(events).toEqual(["spawn-1", "dispose-1-start"])

    disposeGate.resolve()
    expect(await parkPromise).toBe(true)
    const turn2 = await turn2Promise
    await readAllParts(turn2.stream)

    expect(events).toEqual(["spawn-1", "dispose-1-start", "dispose-1-end", "spawn-2"])

    await bridge.disposeAll()
  })
})

describe("Primary-only ACP execution", () => {
  test("kind=generate is refused without disturbing an active primary turn", async () => {
    const { ctx, storage } = makeMockCtx({ directory: "/tmp/repo-gen" })
    const procs: any[] = []
    const primaryGate = deferred<void>()
    let primaryStarted = false

    const bridge = new SessionBridgeManager(
      ctx,
      "/tmp/repo-gen",
      resolvePluginConfig(undefined, {}),
      {
        discoverAgyMcps: () => [],
        createProc: (procOpts) => {
          const idx = procs.length
          const p = makeFakeProc({
            cwd: procOpts.cwd,
            dangerouslySkipPermissions: procOpts.dangerouslySkipPermissions,
            onUpdate: procOpts.onUpdate,
            onPrompt: async (sessionId, _blocks, _proc, emit) => {
              if (idx === 0) {
                primaryStarted = true
                emit({
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "Primary reply" },
                })
                await primaryGate.promise
                return { stopReason: "end_turn" }
              }
              emit({
                sessionUpdate: "agent_thought_chunk",
                content: { type: "text", text: "Thinking..." },
              })
              emit({
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "Transient summary" },
              })
              return { stopReason: "end_turn", usage: { inputTokens: 20, outputTokens: 8 } }
            },
          })
          procs.push(p)
          return p
        },
      },
    )

    const sid = "ses-main-concurrent"
    const lm = bridge.createLanguageModel("gemini-4-neon")

    // Start primary turn and wait until its prompt is in-flight
    const primaryStreamRes = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Long task" }] }],
      headers: {
        "x-opencode-session-id": sid,
        "x-opencode-request-kind": "primary",
      },
    } as any)
    const primaryReaderPromise = readAllParts(primaryStreamRes.stream)
    await waitUntil(() => primaryStarted)

    // Reject auxiliary work before spawning another process or mutating the active turn.
    await expect(lm.doGenerate({
      prompt: [{ role: "user", content: [{ type: "text", text: "Summarize status" }] }],
      headers: { "x-opencode-session-id": sid, "x-opencode-request-kind": "generate" },
    } as any)).rejects.toBeInstanceOf(AntigravityAcpAuxiliaryDisabledError)
    expect(procs.length).toBe(1)

    // Primary turn was completely untouched (no cancel, storage still points to primary session)
    expect(procs[0].state.cancelCalls).toEqual([])
    expect(storage.get(`antigravity-acp:session:${sid}`)).toBe("acp-sess-1")

    primaryGate.resolve()
    const primaryParts = await primaryReaderPromise
    expect(
      primaryParts
        .filter((p) => p.type === "text-delta")
        .map((p) => p.delta)
        .join(""),
    ).toBe("Primary reply")

    await expect(lm.doGenerate({
      prompt: [{ role: "user", content: [{ type: "text", text: "Quick stateless question" }] }],
      headers: {},
    } as any)).rejects.toBeInstanceOf(AntigravityAcpAuxiliaryDisabledError)
    expect(procs.length).toBe(1)
    expect(bridge.hasSession("__default__")).toBe(false)
    expect(storage.has("antigravity-acp:session:__default__")).toBe(false)

    await bridge.disposeAll()
  })

  test("index.ts registers generate hook, experimental.idle hook, and subscribes to revert/moved/archived events", async () => {
    const { ctx, hooks, eventSubscribers } = makeMockCtx()
    const scope = Effect.runSync(Scope.make())
    await Effect.runPromise(pluginDef.effect(ctx).pipe(Scope.provide(scope)))

    expect(hooks.has("generate")).toBe(true)
    expect(hooks.has("experimental.idle")).toBe(true)

    const subscribedTypes = new Set(eventSubscribers.flatMap((s) => s.types))
    expect(subscribedTypes.has("session.revert.committed")).toBe(true)
    expect(subscribedTypes.has("session.moved")).toBe(true)
    expect(subscribedTypes.has("session.archived")).toBe(true)

    // Verify `generate` hook strips ACP notices, clears system/tools for ACP model,
    // and sanitizes ACP hosted tool calls for non-ACP models
    const generateHook = hooks.get("generate")![0]
    const acpInput: any = {
      sessionID: "ses-gen-hook",
      agent: "build",
      model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
      system: [{ type: "text", text: "Outer system prompt" }],
      tools: { bash: { description: "Run shell", input: {} } },
      messages: [
        {
          role: "user",
          metadata: { source: ACP_NOTICE_METADATA_SOURCE },
          content: [{ type: "text", text: "Notice" }],
        },
        {
          role: "user",
          content: [{ type: "text", text: "Real prompt" }],
        },
      ],
    }
    await Effect.runPromise(generateHook(acpInput))
    expect(acpInput.system).toEqual([])
    expect(acpInput.tools).toEqual({})
    expect(acpInput.messages.length).toBe(1)
    expect(acpInput.messages[0].content[0].text).toBe("Real prompt")

    const nonAcpInput: any = {
      sessionID: "ses-gen-hook",
      agent: "build",
      model: { providerID: "openai", id: "gpt-5" },
      system: [{ type: "text", text: "Keep system for non-ACP" }],
      tools: { bash: { description: "Run shell", input: {} } },
      messages: [
        {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              name: "acp_read_file",
              providerExecuted: true,
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
              input: { Path: "/tmp/a.ts" },
            },
          ],
        },
      ],
    }
    await Effect.runPromise(generateHook(nonAcpInput))
    expect(nonAcpInput.system.length).toBe(1)
    expect(nonAcpInput.messages[0].content[0].type).toBe("text")
    expect(nonAcpInput.messages[0].content[0].text).toContain("acp_read_file")

    await Effect.runPromise(Scope.close(scope, { _tag: "Success" } as any))
  })

  test("local title hook remains available and non-primary requests fail closed", async () => {
    const { ctx, hooks } = makeMockCtx({ directory: "/tmp/repo-aux" })
    const scope = Effect.runSync(Scope.make())
    await Effect.runPromise(pluginDef.effect(ctx).pipe(Scope.provide(scope)))

    // Title hook derives a fallback title for image-only first user message
    const titleHook = hooks.get("title")![0]
    const titleInput: any = {
      sessionID: "ses-img-title",
      model: { providerID: ACP_PROVIDER_ID, id: "gemini-4-neon" },
      messages: [
        {
          role: "user",
          content: [{ type: "media", media: { mediaType: "image/png" } }],
        },
      ],
    }
    await Effect.runPromise(titleHook(titleInput))
    expect(titleInput.result).toBe("Image message")
    await Effect.runPromise(Scope.close(scope, { _tag: "Success" } as any))

    let spawned = 0
    const bridge = new SessionBridgeManager(ctx, "/tmp/repo-aux", resolvePluginConfig(undefined, {}), {
      discoverAgyMcps: () => [],
      createProc: () => {
        spawned++
        throw new Error("Unexpected ACP spawn")
      },
    })
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const prompt = [{ role: "user", content: [{ type: "text", text: "Auxiliary task" }] }]
    const cases = [
      { "x-opencode-request-kind": "generate", "x-opencode-session-id": "ses-aux" },
      { "x-opencode-request-kind": "title", "x-opencode-session-id": "ses-aux" },
      { "x-opencode-request-kind": "compaction", "x-opencode-session-id": "ses-aux" },
      { "x-opencode-request-kind": "unknown", "x-opencode-session-id": "ses-aux" },
      { "x-opencode-session-id": "ses-aux" },
      { "x-opencode-request-kind": "primary" },
      { "x-opencode-request-kind": "primary", "x-opencode-session-id": " " },
      {},
    ]
    for (const headers of cases) {
      for (const method of ["doStream", "doGenerate"] as const) {
        try {
          await lm[method]({ prompt, headers } as any)
          throw new Error("Expected terminal auxiliary refusal")
        } catch (error) {
          expect(error).toBeInstanceOf(AntigravityAcpAuxiliaryDisabledError)
          const refusal = error as AntigravityAcpAuxiliaryDisabledError
          expect(refusal.statusCode).toBe(400)
          expect(refusal.isRetryable).toBe(false)
          expect(Reflect.get(refusal, Symbol.for("vercel.ai.error.AI_APICallError"))).toBe(true)
          expect(isNonRetryableAcpError(refusal)).toBe(true)
          expect(isNonRetryableAcpError({ name: refusal.name, message: refusal.message })).toBe(true)
        }
      }
    }
    const ac = new AbortController()
    ac.abort(new Error("user cancelled startup"))
    await expect(lm.doStream({ prompt, headers: {}, abortSignal: ac.signal } as any))
      .rejects.toThrow("user cancelled startup")
    expect(spawned).toBe(0)
    expect(bridge.hasSession("ses-aux")).toBe(false)

    await bridge.disposeAll()
  })
})
