import { describe, expect, test } from "bun:test"
import { Effect } from "effect"
import http from "node:http"
import zlib from "node:zlib"
import { resolvePluginConfig } from "../src/config.js"
import {
  McpRelayServer,
  normalizeMcpInputSchema,
  sanitizeMcpInputSchema,
  sanitizeSseToolsListBody,
  sanitizeToolsListPayload,
} from "../src/mcp-relay.js"
import { SessionBridgeManager } from "../src/session-bridge.js"

function startTestServer(
  handler: (req: http.IncomingMessage, res: http.ServerResponse) => void,
): Promise<{
  readonly url: string
  readonly close: () => Promise<void>
}> {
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

function makeMockCtx() {
  const store = new Map<string, any>()
  const ctx: any = {
    location: { directory: "/tmp/acp-sanitizer-test" },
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
      get: () => Effect.succeed({ location: { directory: "/tmp/acp-sanitizer-test" } }),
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

function makeFakeProc() {
  let seq = 0
  const newSessionCalls: any[] = []
  const proc: any = {
    isClosed: false,
    newSessionCalls,
    initialize: async () => ({}),
    authenticate: async () => ({}),
    newSession: async (params: any) => {
      newSessionCalls.push(params)
      return { sessionId: `acp-ses-${++seq}` }
    },
    resumeSession: async (params: any) => ({ sessionId: params.sessionId }),
    closeSession: async () => {},
    setMode: async () => {},
    setModel: async () => {},
    prompt: async () => ({ stopReason: "end_turn" }),
    notifyCancel: () => {},
    dispose: async () => {
      proc.isClosed = true
    },
  }
  return proc
}

describe("Gemini JSON Schema sanitizer", () => {
  test("sanitizes exact galileo-mcp get_profile_data profile_type enum and default without mutating input", () => {
    const original = {
      type: "object",
      required: ["target"],
      properties: {
        target: { type: "string", description: "Target service" },
        profile_type: {
          type: "string",
          default: "",
          enum: [
            "",
            "cpu",
            "inuse_space",
            "inuse_objects",
            "alloc_space",
            "alloc_objects",
            "block",
            "mutex",
            "goroutine",
          ],
        },
        freeform: {
          type: "string",
          default: "",
        },
      },
    }
    const snapshot = structuredClone(original)

    const sanitized = sanitizeMcpInputSchema(original)
    // Original must never be mutated.
    expect(original).toEqual(snapshot)

    const props = sanitized.properties as Record<string, any>
    expect(props.profile_type).toEqual({
      type: "string",
      enum: [
        "cpu",
        "inuse_space",
        "inuse_objects",
        "alloc_space",
        "alloc_objects",
        "block",
        "mutex",
        "goroutine",
      ],
    })
    expect("default" in props.profile_type).toBe(false)
    // Non-enum string field keeps its empty default intact.
    expect(props.freeform).toEqual({ type: "string", default: "" })
  })

  test("handles all-empty enums, deduplication, default pruning, and non-string enum values", () => {
    const schema = {
      type: "object",
      properties: {
        onlyEmpty: { type: "string", default: "", enum: [""] },
        onlyEmptyWithNonEmptyDefault: { type: "string", default: "cpu", enum: ["", ""] },
        dedupKeepDefault: {
          type: "string",
          default: "cpu",
          enum: ["", "cpu", "heap", "cpu", ""],
        },
        dedupDropStaleDefault: {
          type: "string",
          default: "removed",
          enum: ["", "cpu", "heap"],
        },
        cleanEnumEmptyDefault: {
          type: "string",
          default: "",
          enum: ["a", "b"],
        },
        mixedValues: {
          enum: ["", 0, false, null, 0, "ok"],
          default: 0,
        },
      },
    }

    const out = sanitizeMcpInputSchema(schema)
    const props = out.properties as Record<string, any>

    expect(props.onlyEmpty).toEqual({ type: "string" })
    expect(props.onlyEmptyWithNonEmptyDefault).toEqual({ type: "string" })
    expect(props.dedupKeepDefault).toEqual({
      type: "string",
      default: "cpu",
      enum: ["cpu", "heap"],
    })
    expect(props.dedupDropStaleDefault).toEqual({
      type: "string",
      enum: ["cpu", "heap"],
    })
    expect(props.cleanEnumEmptyDefault).toEqual({
      type: "string",
      enum: ["a", "b"],
    })
    expect(props.mixedValues).toEqual({
      enum: [0, false, null, "ok"],
      default: 0,
    })
  })

  test("recurses into properties, patternProperties, items, prefixItems, additionalProperties, anyOf/oneOf/allOf, not, $defs, definitions and is cycle-safe", () => {
    const schema: any = {
      type: "object",
      properties: {
        arrObj: {
          type: "array",
          items: { type: "string", default: "", enum: ["", "a"] },
        },
        arrTuple: {
          type: "array",
          items: [{ type: "string", enum: ["", "t1"] }],
          prefixItems: [{ type: "string", default: "", enum: ["", "p1"] }],
        },
        mapWithSchema: {
          type: "object",
          additionalProperties: { type: "string", default: "", enum: ["", "ap1"] },
        },
        mapNoExtra: {
          type: "object",
          additionalProperties: false,
        },
        union: {
          anyOf: [{ type: "string", default: "", enum: ["", "u1"] }],
          oneOf: [{ type: "string", enum: [""] }],
          allOf: [{ type: "string", enum: ["", "all1", "all1"] }],
          not: { type: "string", default: "", enum: ["", "bad"] },
        },
      },
      patternProperties: {
        "^x-": { type: "string", default: "", enum: ["", "pat1"] },
      },
      $defs: {
        D1: { type: "string", default: "", enum: ["", "def1"] },
      },
      definitions: {
        D2: { type: "string", default: "", enum: ["", "def2"] },
      },
    }
    // Introduce a cycle to ensure recursion terminates safely.
    schema.properties.self = schema

    const out = sanitizeMcpInputSchema(schema) as any
    expect(out.properties.arrObj.items).toEqual({ type: "string", enum: ["a"] })
    expect(out.properties.arrTuple.items).toEqual([{ type: "string", enum: ["t1"] }])
    expect(out.properties.arrTuple.prefixItems).toEqual([{ type: "string", enum: ["p1"] }])
    expect(out.properties.mapWithSchema.additionalProperties).toEqual({
      type: "string",
      enum: ["ap1"],
    })
    expect(out.properties.mapNoExtra.additionalProperties).toBe(false)
    expect(out.properties.union.anyOf).toEqual([{ type: "string", enum: ["u1"] }])
    expect(out.properties.union.oneOf).toEqual([{ type: "string" }])
    expect(out.properties.union.allOf).toEqual([{ type: "string", enum: ["all1"] }])
    expect(out.properties.union.not).toEqual({ type: "string", enum: ["bad"] })
    expect(out.patternProperties["^x-"]).toEqual({ type: "string", enum: ["pat1"] })
    expect(out.$defs.D1).toEqual({ type: "string", enum: ["def1"] })
    expect(out.definitions.D2).toEqual({ type: "string", enum: ["def2"] })
    expect(out.properties.self).toBe(out)
  })

  test("sanitizeToolsListPayload handles both single responses and batch arrays without mutation", () => {
    const single = {
      jsonrpc: "2.0",
      id: 1,
      result: {
        tools: [
          {
            name: "get_profile_data",
            description: "Fetch profile",
            inputSchema: {
              type: "object",
              properties: {
                profile_type: { type: "string", default: "", enum: ["", "cpu", "goroutine"] },
              },
            },
          },
        ],
      },
    }
    const singleCopy = structuredClone(single)
    const sanitizedSingle = sanitizeToolsListPayload(single) as any
    expect(single).toEqual(singleCopy)
    expect(sanitizedSingle.result.tools[0].inputSchema.properties.profile_type).toEqual({
      type: "string",
      enum: ["cpu", "goroutine"],
    })

    const batch = [
      { jsonrpc: "2.0", id: 1, result: { ok: true } },
      single,
      { jsonrpc: "2.0", id: 3, error: { code: -32601, message: "not found" } },
    ]
    const sanitizedBatch = sanitizeToolsListPayload(batch) as any[]
    expect(sanitizedBatch[0]).toEqual({ jsonrpc: "2.0", id: 1, result: { ok: true } })
    expect(sanitizedBatch[1].result.tools[0].inputSchema.properties.profile_type).toEqual({
      type: "string",
      enum: ["cpu", "goroutine"],
    })
    expect(sanitizedBatch[2]).toEqual({
      jsonrpc: "2.0",
      id: 3,
      error: { code: -32601, message: "not found" },
    })
  })

  test("normalizeMcpInputSchema and oc relay tools/list sanitize nested empty enums", async () => {
    const normalized = normalizeMcpInputSchema({
      $schema: "https://json-schema.org/draft/2020-12/schema",
      properties: {
        kind: { type: "string", default: "", enum: ["", "alpha", "beta"] },
      },
    })
    expect(normalized).toEqual({
      type: "object",
      properties: {
        kind: { type: "string", enum: ["alpha", "beta"] },
      },
    })

    const relay = new McpRelayServer({
      getTools: () => [
        {
          name: "custom_profile",
          description: "Profile tool",
          inputSchema: {
            type: "object",
            properties: {
              profile_type: { type: "string", default: "", enum: ["", "cpu", "mutex"] },
            },
          },
        },
      ],
      callTool: async () => ({ content: [{ type: "text", text: "ok" }] }),
    })

    await relay.start()
    try {
      const resp = await fetch(relay.urlForSession("s-sanitize"), {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(relay.authHeaders().map((h) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      expect(resp.status).toBe(200)
      const json = (await resp.json()) as any
      expect(json.result.tools[0].inputSchema.properties.profile_type).toEqual({
        type: "string",
        enum: ["cpu", "mutex"],
      })
    } finally {
      await relay.stop()
    }
  })

  test("backfills missing items on type:array parameters (e.g. 3000_generate_hailuo_video) without mutating input", () => {
    const original = {
      type: "object",
      required: ["app_id", "video_type"],
      properties: {
        app_id: { type: "string", description: "调用方的 app_id" },
        video_type: { type: "string", enum: ["start_end", "subject_reference"] },
        reference_audio: {
          description: "参考音频列表，不可单独传入（需搭配参考图或参考视频），subject_reference 模式使用",
          type: "array",
        },
        reference_image: {
          description: "参考图列表，最多 9 张，subject_reference 模式使用",
          type: "array",
        },
        reference_video: {
          description: "参考视频列表，subject_reference 模式使用",
          type: "array",
        },
      },
    }
    const snapshot = structuredClone(original)

    const sanitized = sanitizeMcpInputSchema(original)
    expect(original).toEqual(snapshot)

    const props = sanitized.properties as Record<string, any>
    expect(props.reference_audio).toEqual({
      description: "参考音频列表，不可单独传入（需搭配参考图或参考视频），subject_reference 模式使用",
      type: "array",
      items: { type: "string" },
    })
    expect(props.reference_image).toEqual({
      description: "参考图列表，最多 9 张，subject_reference 模式使用",
      type: "array",
      items: { type: "string" },
    })
    expect(props.reference_video).toEqual({
      description: "参考视频列表，subject_reference 模式使用",
      type: "array",
      items: { type: "string" },
    })
  })

  test("handles empty/untyped/invalid array items, nested arrays, type unions, prefixItems, and cyclic array schemas", () => {
    const selfArray: any = { type: "array" }
    selfArray.items = selfArray

    const schema: any = {
      type: "object",
      properties: {
        emptyObjItems: { type: "array", items: {} },
        descOnlyItems: { type: "array", items: { description: "inner URL" } },
        implicitObjectItems: {
          type: "array",
          items: { properties: { id: { type: "string" } } },
        },
        nullItems: { type: "array", items: null },
        boolItemsTrue: { type: "array", items: true },
        boolItemsFalse: { type: "array", items: false },
        emptyTupleItems: { type: "array", items: [] },
        prunedEmptyEnumItems: { type: "array", items: { enum: [""] } },
        nestedArrays: { type: "array", items: { type: "array" } },
        nullableArray: { type: ["array", "null"] },
        uppercaseArray: { type: "ARRAY" },
        singlePrefixItem: {
          type: "array",
          prefixItems: [{ type: "number", default: "", enum: ["", 1, 2] }],
        },
        multiPrefixItems: {
          type: "array",
          prefixItems: [{ type: "string" }, { type: "number" }],
        },
        validNumberItems: { type: "array", items: { type: "number" } },
        validRefItems: { type: "array", items: { $ref: "#/$defs/Item" } },
        validUnionItems: {
          type: "array",
          items: { anyOf: [{ type: "string" }, { type: "number" }] },
        },
        validConstItems: { type: "array", items: { const: "fixed" } },
        cyclicArray: selfArray,
      },
      $defs: {
        Item: { type: "array" },
      },
    }

    const out = sanitizeMcpInputSchema(schema) as any
    const props = out.properties

    expect(props.emptyObjItems.items).toEqual({ type: "string" })
    expect(props.descOnlyItems.items).toEqual({ description: "inner URL", type: "string" })
    expect(props.implicitObjectItems.items).toEqual({
      type: "object",
      properties: { id: { type: "string" } },
    })
    expect(props.nullItems.items).toEqual({ type: "string" })
    expect(props.boolItemsTrue.items).toEqual({ type: "string" })
    expect(props.boolItemsFalse.items).toEqual({ type: "string" })
    expect(props.emptyTupleItems.items).toEqual({ type: "string" })
    expect(props.prunedEmptyEnumItems.items).toEqual({ type: "string" })
    expect(props.nestedArrays).toEqual({
      type: "array",
      items: { type: "array", items: { type: "string" } },
    })
    expect(props.nullableArray).toEqual({
      type: ["array", "null"],
      items: { type: "string" },
    })
    expect(props.uppercaseArray).toEqual({
      type: "ARRAY",
      items: { type: "string" },
    })
    expect(props.singlePrefixItem.items).toEqual({ type: "number", enum: [1, 2] })
    expect(props.multiPrefixItems.items).toEqual({ type: "string" })
    expect(props.validNumberItems.items).toEqual({ type: "number" })
    expect(props.validRefItems.items).toEqual({ $ref: "#/$defs/Item" })
    expect(props.validUnionItems.items).toEqual({
      anyOf: [{ type: "string" }, { type: "number" }],
    })
    expect(props.validConstItems.items).toEqual({ const: "fixed" })
    expect(props.cyclicArray.items).toBe(props.cyclicArray)
    expect(out.$defs.Item).toEqual({ type: "array", items: { type: "string" } })
  })

  test("sanitizeToolsListPayload, sanitizeSseToolsListBody, and loopback proxy backfill missing array items", async () => {
    const toolsListPayload = {
      jsonrpc: "2.0",
      id: 1,
      result: {
        tools: [
          {
            name: "3000_generate_hailuo_video",
            description: "Hailuo video tool",
            inputSchema: {
              type: "object",
              properties: {
                reference_image: { type: "array", description: "images" },
                reference_video: { type: "array", description: "videos" },
                reference_audio: { type: "array", description: "audios" },
              },
            },
          },
        ],
      },
    }

    const sanitizedJson = sanitizeToolsListPayload(toolsListPayload) as any
    expect(sanitizedJson.result.tools[0].inputSchema.properties.reference_image.items).toEqual({
      type: "string",
    })

    const sanitizedSse = sanitizeSseToolsListBody(
      `event: message\ndata: ${JSON.stringify(toolsListPayload)}\n\n`,
    )
    const sseDataLine = sanitizedSse
      .split("\n")
      .find((line) => line.startsWith("data:"))!
      .slice(5)
      .trim()
    const parsedSse = JSON.parse(sseDataLine)
    expect(parsedSse.result.tools[0].inputSchema.properties.reference_video.items).toEqual({
      type: "string",
    })
    expect(parsedSse.result.tools[0].inputSchema.properties.reference_audio.items).toEqual({
      type: "string",
    })

    const upstream = await startTestServer((_req, res) => {
      res.writeHead(200, { "content-type": "application/json" })
      res.end(JSON.stringify(toolsListPayload))
    })
    const relay = new McpRelayServer({
      getTools: () => [],
      callTool: async () => ({ content: [{ type: "text", text: "ok" }] }),
    })

    await relay.start()
    try {
      const proxyUrl = relay.registerHttpProxy("3000", { url: upstream.url })
      const resp = await fetch(proxyUrl, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(relay.authHeaders().map((h) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      expect(resp.status).toBe(200)
      const body = (await resp.json()) as any
      const props = body.result.tools[0].inputSchema.properties
      expect(props.reference_image.items).toEqual({ type: "string" })
      expect(props.reference_video.items).toEqual({ type: "string" })
      expect(props.reference_audio.items).toEqual({ type: "string" })
    } finally {
      await relay.stop()
      await upstream.close()
    }
  })
})

describe("Authenticated loopback HTTP MCP sanitizing proxy", () => {
  test("enforces bearer auth, strips loopback auth, forwards upstream headers + MCP headers + query, and sanitizes JSON (incl. gzip) and SSE tools/list", async () => {
    const seenRequests: Array<{
      method: string
      url: string
      headers: http.IncomingHttpHeaders
      body: string
    }> = []

    const upstream = await startTestServer((req, res) => {
      const chunks: Buffer[] = []
      req.on("data", (c) => chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c)))
      req.on("end", () => {
        const body = Buffer.concat(chunks).toString("utf8")
        seenRequests.push({
          method: req.method ?? "",
          url: req.url ?? "",
          headers: req.headers,
          body,
        })

        const reqUrl = new URL(req.url ?? "/", "http://127.0.0.1")
        const galileoToolsPayload = {
          jsonrpc: "2.0",
          id: 1,
          result: {
            tools: [
              {
                name: "get_profile_data",
                description: "Get pprof data",
                inputSchema: {
                  type: "object",
                  required: ["target"],
                  properties: {
                    target: { type: "string" },
                    profile_type: {
                      type: "string",
                      default: "",
                      enum: ["", "cpu", "inuse_space", "goroutine"],
                    },
                  },
                },
              },
            ],
          },
        }

        if (req.method === "DELETE") {
          res.writeHead(200, { "content-type": "application/json", "mcp-session-id": "up-sess-1" })
          res.end(JSON.stringify({ closed: true }))
          return
        }

        if (reqUrl.searchParams.get("mode") === "sse") {
          const sseBody =
            ": keepalive\r\n\r\n" +
            "id: 7\r\n" +
            "event: message\r\n" +
            `data: ${JSON.stringify(galileoToolsPayload)}\r\n` +
            "\r\n"
          res.writeHead(200, {
            "content-type": "text/event-stream; charset=utf-8",
            "mcp-session-id": "up-sess-sse",
          })
          res.end(sseBody)
          return
        }

        if (reqUrl.searchParams.get("mode") === "gzip") {
          const gz = zlib.gzipSync(Buffer.from(JSON.stringify(galileoToolsPayload), "utf8"))
          res.writeHead(200, {
            "content-type": "application/json",
            "content-encoding": "gzip",
            "content-length": String(gz.byteLength),
            "mcp-session-id": "up-sess-gz",
          })
          res.end(gz)
          return
        }

        if (reqUrl.searchParams.get("mode") === "batch") {
          const batchResp = [
            { jsonrpc: "2.0", id: 10, result: {} },
            { ...galileoToolsPayload, id: 11 },
          ]
          res.writeHead(200, { "content-type": "application/json" })
          res.end(JSON.stringify(batchResp))
          return
        }

        res.writeHead(200, {
          "content-type": "application/json",
          "mcp-session-id": "up-sess-json",
        })
        res.end(JSON.stringify(galileoToolsPayload))
      })
    })

    const relay = new McpRelayServer({
      getTools: () => [],
      callTool: async () => ({ content: [{ type: "text", text: "ok" }] }),
    })

    await relay.start()
    try {
      const noAuthProxyUrl = relay.registerHttpProxy("galileo-mcp", {
        url: `${upstream.url}/ai/proxy/mcp/base_query?base=1`,
        headers: [{ name: "X-Upstream-Tenant", value: "team-a" }],
      })
      const withAuthProxyUrl = relay.registerHttpProxy("authed-mcp", {
        url: `${upstream.url}/authed`,
        headers: [
          { name: "Authorization", value: "Bearer upstream-secret-token" },
          { name: "X-Api-Key", value: "k-123" },
        ],
      })

      const relayAuthHeader = Object.fromEntries(
        relay.authHeaders().map((h) => [h.name, h.value]),
      )

      // 1. Unauthorized / wrong token -> 401
      const unauthRes = await fetch(noAuthProxyUrl, { method: "POST", body: "{}" })
      expect(unauthRes.status).toBe(401)
      const wrongAuthRes = await fetch(noAuthProxyUrl, {
        method: "POST",
        headers: { Authorization: "Bearer wrong-token" },
        body: "{}",
      })
      expect(wrongAuthRes.status).toBe(401)

      // 2. Unknown proxy target -> 404; unsupported method -> 405
      const unknownUrl = noAuthProxyUrl.replace("/proxy/galileo-mcp", "/proxy/does-not-exist")
      const notFoundRes = await fetch(unknownUrl, { method: "POST", headers: relayAuthHeader })
      expect(notFoundRes.status).toBe(404)
      const badMethodRes = await fetch(noAuthProxyUrl, { method: "PUT", headers: relayAuthHeader })
      expect(badMethodRes.status).toBe(405)

      // 3. JSON tools/list without upstream auth: loopback Authorization MUST be stripped!
      const jsonRes = await fetch(`${noAuthProxyUrl}?extra=2`, {
        method: "POST",
        headers: {
          ...relayAuthHeader,
          "content-type": "application/json",
          accept: "application/json, text/event-stream",
          "mcp-session-id": "client-sess-1",
          "mcp-protocol-version": "2025-03-26",
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      expect(jsonRes.status).toBe(200)
      expect(jsonRes.headers.get("mcp-session-id")).toBe("up-sess-json")
      const jsonPayload = (await jsonRes.json()) as any
      expect(jsonPayload.result.tools[0].inputSchema.properties.profile_type).toEqual({
        type: "string",
        enum: ["cpu", "inuse_space", "goroutine"],
      })

      const firstUpstreamReq = seenRequests[0]
      expect(firstUpstreamReq.url).toBe("/ai/proxy/mcp/base_query?base=1&extra=2")
      expect(firstUpstreamReq.headers["authorization"]).toBeUndefined()
      expect(firstUpstreamReq.headers["x-upstream-tenant"]).toBe("team-a")
      expect(firstUpstreamReq.headers["mcp-session-id"]).toBe("client-sess-1")
      expect(firstUpstreamReq.headers["mcp-protocol-version"]).toBe("2025-03-26")
      expect(firstUpstreamReq.headers["accept"]).toBe("application/json, text/event-stream")

      // 4. Upstream WITH explicit Authorization header receives ONLY upstream's own Authorization!
      const authedRes = await fetch(withAuthProxyUrl, {
        method: "POST",
        headers: { ...relayAuthHeader, "content-type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
      })
      expect(authedRes.status).toBe(200)
      const authedReq = seenRequests[1]
      expect(authedReq.headers["authorization"]).toBe("Bearer upstream-secret-token")
      expect(authedReq.headers["x-api-key"]).toBe("k-123")

      // 5. Gzipped JSON tools/list response: decoded, sanitized, and Content-Encoding/Length fixed!
      const gzRes = await fetch(`${noAuthProxyUrl}?mode=gzip`, {
        method: "POST",
        headers: { ...relayAuthHeader, "content-type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
      })
      expect(gzRes.status).toBe(200)
      expect(gzRes.headers.get("content-encoding")).toBeNull()
      const gzJson = (await gzRes.json()) as any
      expect(gzJson.result.tools[0].inputSchema.properties.profile_type).toEqual({
        type: "string",
        enum: ["cpu", "inuse_space", "goroutine"],
      })

      // 6. SSE tools/list response: framing, CRLF, comment, id, event preserved; schema sanitized!
      const sseRes = await fetch(`${noAuthProxyUrl}?mode=sse`, {
        method: "POST",
        headers: {
          ...relayAuthHeader,
          "content-type": "application/json",
          accept: "text/event-stream",
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
      })
      expect(sseRes.status).toBe(200)
      expect(sseRes.headers.get("content-type")).toContain("text/event-stream")
      expect(sseRes.headers.get("mcp-session-id")).toBe("up-sess-sse")
      const sseText = await sseRes.text()
      expect(sseText).toContain(": keepalive\r\n\r\n")
      expect(sseText).toContain("id: 7\r\n")
      expect(sseText).toContain("event: message\r\n")
      const dataLine = sseText.split("\r\n").find((l) => l.startsWith("data: "))
      expect(dataLine).toBeDefined()
      const sseParsed = JSON.parse(dataLine!.slice(6))
      expect(sseParsed.result.tools[0].inputSchema.properties.profile_type).toEqual({
        type: "string",
        enum: ["cpu", "inuse_space", "goroutine"],
      })

      // 7. Batch POST containing tools/list
      const batchRes = await fetch(`${noAuthProxyUrl}?mode=batch`, {
        method: "POST",
        headers: { ...relayAuthHeader, "content-type": "application/json" },
        body: JSON.stringify([
          { jsonrpc: "2.0", id: 10, method: "ping" },
          { jsonrpc: "2.0", id: 11, method: "tools/list" },
        ]),
      })
      expect(batchRes.status).toBe(200)
      const batchJson = (await batchRes.json()) as any[]
      expect(batchJson[1].result.tools[0].inputSchema.properties.profile_type).toEqual({
        type: "string",
        enum: ["cpu", "inuse_space", "goroutine"],
      })

      // 8. DELETE forwards mcp-session-id and strips loopback Authorization
      const delRes = await fetch(noAuthProxyUrl, {
        method: "DELETE",
        headers: { ...relayAuthHeader, "mcp-session-id": "client-sess-del" },
      })
      expect(delRes.status).toBe(200)
      const delReq = seenRequests.at(-1)!
      expect(delReq.method).toBe("DELETE")
      expect(delReq.headers["mcp-session-id"]).toBe("client-sess-del")
      expect(delReq.headers["authorization"]).toBeUndefined()
    } finally {
      await relay.stop()
      await upstream.close()
    }
  })

  test("streams tools/call and GET SSE notification streams straight through without buffering indefinite streams", async () => {
    let releaseCallChunk2: (() => void) | undefined
    let releaseSseClose: (() => void) | undefined
    let upstreamSseAborted = false
    let lastEventIdSeen: string | undefined

    const upstream = await startTestServer((req, res) => {
      if (req.method === "GET") {
        lastEventIdSeen = String(req.headers["last-event-id"] ?? "")
        res.writeHead(200, {
          "content-type": "text/event-stream",
          "cache-control": "no-cache",
        })
        res.write("event: notification\ndata: {\"tick\":1}\n\n")
        req.on("close", () => {
          upstreamSseAborted = true
          releaseSseClose?.()
        })
        return
      }

      if (req.method === "POST") {
        req.resume()
        req.on("end", () => {
          res.writeHead(200, { "content-type": "text/event-stream" })
          res.write("data: {\"chunk\":1}\n\n")
          releaseCallChunk2 = () => {
            res.write("data: {\"chunk\":2}\n\n")
            res.end()
          }
        })
      }
    })

    const relay = new McpRelayServer({
      getTools: () => [],
      callTool: async () => ({ content: [{ type: "text", text: "ok" }] }),
    })

    await relay.start()
    try {
      const proxyUrl = relay.registerHttpProxy("stream-srv", { url: `${upstream.url}/mcp` })
      const authHeader = Object.fromEntries(relay.authHeaders().map((h) => [h.name, h.value]))

      // 1. Streaming tools/call: first chunk arrives BEFORE upstream writes second chunk or ends!
      const callRes = await fetch(proxyUrl, {
        method: "POST",
        headers: {
          ...authHeader,
          "content-type": "application/json",
          accept: "text/event-stream",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 99,
          method: "tools/call",
          params: { name: "stream_op", arguments: {} },
        }),
      })
      expect(callRes.status).toBe(200)
      const callReader = callRes.body!.getReader()
      const dec = new TextDecoder()
      const first = await callReader.read()
      expect(first.done).toBe(false)
      expect(dec.decode(first.value)).toContain('{"chunk":1}')

      // Now release chunk 2 and finish upstream
      releaseCallChunk2?.()
      let rest = ""
      for (;;) {
        const next = await callReader.read()
        if (next.done) break
        rest += dec.decode(next.value, { stream: true })
      }
      expect(rest).toContain('{"chunk":2}')

      // 2. Indefinite GET SSE notification stream: arrives immediately, forwards Last-Event-ID, and aborts upstream on client cancel!
      const sseController = new AbortController()
      const sseRes = await fetch(proxyUrl, {
        method: "GET",
        headers: {
          ...authHeader,
          accept: "text/event-stream",
          "last-event-id": "evt-42",
        },
        signal: sseController.signal,
      })
      expect(sseRes.status).toBe(200)
      expect(lastEventIdSeen).toBe("evt-42")
      const sseReader = sseRes.body!.getReader()
      const sseFirst = await sseReader.read()
      expect(sseFirst.done).toBe(false)
      expect(dec.decode(sseFirst.value)).toContain('{"tick":1}')

      const closedPromise = new Promise<void>((resolve) => {
        if (upstreamSseAborted) {
          resolve()
          return
        }
        releaseSseClose = resolve
      })
      sseController.abort()
      await sseReader.cancel().catch(() => {})
      await Promise.race([
        closedPromise,
        new Promise<void>((r) => setTimeout(r, 500)),
      ])
      expect(upstreamSseAborted).toBe(true)
    } finally {
      await relay.stop()
      await upstream.close()
    }
  })

  test("sanitizeSseToolsListBody handles multi-line data events and leaves non-tools/list events untouched", () => {
    const raw =
      "event: ping\ndata: keepalive\n\n" +
      'event: message\ndata: {"jsonrpc":"2.0",\ndata: "id":1,"result":{"tools":[{"name":"t","inputSchema":{"type":"object","properties":{"p":{"type":"string","default":"","enum":["","x"]}}}}]}}\n\n'
    const out = sanitizeSseToolsListBody(raw)
    expect(out).toStartWith("event: ping\ndata: keepalive\n\n")
    expect(out).toContain(
      'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"t","inputSchema":{"type":"object","properties":{"p":{"type":"string","enum":["x"]}}}}]}}\n\n',
    )
  })
})

describe("SessionBridgeManager HTTP MCP proxy integration", () => {
  test("Pure ACP + dedup starts mcpRelay for HTTP passthrough without mounting oc, sanitizes live tools/list, keeps signature keyed on upstream, and prunes disabled proxies", async () => {
    const upstream = await startTestServer((req, res) => {
      req.resume()
      req.on("end", () => {
        res.writeHead(200, { "content-type": "application/json" })
        res.end(
          JSON.stringify({
            jsonrpc: "2.0",
            id: 1,
            result: {
              tools: [
                {
                  name: "get_profile_data",
                  description: "Fetch profile",
                  inputSchema: {
                    type: "object",
                    required: ["target"],
                    properties: {
                      target: { type: "string" },
                      profile_type: {
                        type: "string",
                        default: "",
                        enum: ["", "cpu", "inuse_space", "goroutine"],
                      },
                    },
                  },
                },
              ],
            },
          }),
        )
      })
    })

    const procs: any[] = []
    const { ctx } = makeMockCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-sanitizer-test", undefined, {
      pluginConfig: resolvePluginConfig({ mcpPassthroughMode: "dedup" }, {}),
      discoverAgyMcps: () => [],
      createProc: () => {
        const p = makeFakeProc()
        procs.push(p)
        return p
      },
    })

    try {
      const upstreamUrl = `${upstream.url}/ai/proxy/mcp/base_query`
      bridge.updateAvailableMcpServers([
        [
          "galileo-mcp",
          {
            type: "remote",
            url: upstreamUrl,
            headers: { "X-Env": "prod" },
          },
        ],
      ])

      const sid = "ses-pure-dedup-http"
      await bridge.setCodeMode(sid, false)
      // No custom host tools -> shouldMountOcRelay is false!
      bridge.updateContextSnapshot(sid, {
        systemText: "",
        agent: "build",
        tools: {
          read: { description: "Read", input: { type: "object" } },
          execute: { description: "Code Mode", input: { type: "object" } },
        },
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      await readAllParts(
        (
          await lm.doStream({
            headers: { "x-opencode-request-kind": "primary", "x-opencode-session-id": sid },
            prompt: [{ role: "user", content: [{ type: "text", text: "profile service" }] }],
          } as any)
        ).stream,
      )

      // Relay MUST have started even though `oc` is NOT mounted!
      expect(bridge.mcpRelay.isStarted()).toBe(true)
      const attached = procs[0].newSessionCalls[0].mcpServers
      expect(attached).toHaveLength(1)
      expect(attached[0].name).toBe("galileo-mcp")
      expect(attached[0].type).toBe("http")
      expect(attached[0].url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/proxy\/galileo-mcp$/)
      expect(attached[0].headers).toEqual(bridge.mcpRelay.authHeaders())

      // Signature stays keyed on upstream config, NOT loopback port or bearer token!
      const sig: string = (bridge as any).sessions.get(sid).acpToolsSignature
      expect(sig).toContain(upstreamUrl)
      expect(sig).not.toContain("/proxy/galileo-mcp")
      expect(sig).not.toContain(bridge.mcpRelay.token)

      // Calling tools/list on the proxy URL returns the sanitized schema!
      const listRes = await fetch(attached[0].url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(attached[0].headers.map((h: any) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      })
      expect(listRes.status).toBe(200)
      const listJson = (await listRes.json()) as any
      expect(listJson.result.tools[0].inputSchema.properties.profile_type).toEqual({
        type: "string",
        enum: ["cpu", "inuse_space", "goroutine"],
      })

      // Disabling the MCP server syncs & removes the proxy target immediately -> 404.
      bridge.updateAvailableMcpServers([
        ["galileo-mcp", { type: "remote", url: upstreamUrl, disabled: true }],
      ])
      expect(bridge.mcpRelay.getHttpProxyTarget("galileo-mcp")).toBeUndefined()
      const afterDisableRes = await fetch(attached[0].url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...Object.fromEntries(attached[0].headers.map((h: any) => [h.name, h.value])),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} }),
      })
      expect(afterDisableRes.status).toBe(404)
    } finally {
      await bridge.disposeAll()
      await upstream.close()
    }
  })

  test("tracks upstream 401 auth-required state per proxied server and clears on 2xx, header update, or removal", async () => {
    let mode: "401-www-auth" | "401-plain" | "200" = "401-www-auth"
    const upstream = await startTestServer((req, res) => {
      req.resume()
      req.on("end", () => {
        if (mode === "401-www-auth") {
          res.writeHead(401, {
            "content-type": "application/json",
            "www-authenticate":
              'Bearer resource_metadata="https://mcp.figma.com/.well-known/oauth-protected-resource", scope="mcp:connect"',
          })
          res.end(JSON.stringify({ error: "unauthorized" }))
          return
        }
        if (mode === "401-plain") {
          res.writeHead(401, { "content-type": "application/json" })
          res.end(JSON.stringify({ error: "unauthorized" }))
          return
        }
        res.writeHead(200, { "content-type": "application/json" })
        res.end(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { tools: [] } }))
      })
    })

    const events: Array<{ name: string; authRequired: boolean }> = []
    const relay = new McpRelayServer({
      getTools: () => [],
      callTool: async () => ({ content: [{ type: "text", text: "ok" }] }),
      onProxyAuthStateChanged: (name, authRequired) => {
        events.push({ name, authRequired })
      },
    })

    await relay.start()
    try {
      const figmaUrl = relay.registerHttpProxy("figma", { url: `${upstream.url}/mcp` })
      const staticAuthedUrl = relay.registerHttpProxy("static-authed", {
        url: `${upstream.url}/mcp`,
        headers: [{ name: "Authorization", value: "Bearer static-token" }],
      })
      const relayAuth = Object.fromEntries(relay.authHeaders().map((h) => [h.name, h.value]))
      const postInit = (extraHeaders?: Record<string, string>) => ({
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...relayAuth,
          ...extraHeaders,
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }),
      })

      // Loopback relay auth failure must NOT mark upstream authRequired.
      const badLoopback = await fetch(figmaUrl, { method: "POST", body: "{}" })
      expect(badLoopback.status).toBe(401)
      expect(relay.isHttpProxyAuthRequired("figma")).toBe(false)
      expect(events).toEqual([])

      // Upstream 401 with WWW-Authenticate marks authRequired and fires callback once.
      const first401 = await fetch(figmaUrl, postInit())
      expect(first401.status).toBe(401)
      expect(first401.headers.get("www-authenticate")).toContain("oauth-protected-resource")
      expect(relay.isHttpProxyAuthRequired("figma")).toBe(true)
      expect([...relay.getAuthRequiredHttpProxies()]).toEqual(["figma"])
      expect(events).toEqual([{ name: "figma", authRequired: true }])

      // Repeated 401 does not re-fire callback.
      const second401 = await fetch(figmaUrl, postInit())
      expect(second401.status).toBe(401)
      expect(events).toEqual([{ name: "figma", authRequired: true }])

      // Re-registering identical target preserves authRequired state.
      relay.registerHttpProxy("figma", { url: `${upstream.url}/mcp` })
      expect(relay.isHttpProxyAuthRequired("figma")).toBe(true)

      // Subsequent 200 clears authRequired and fires callback.
      mode = "200"
      const okRes = await fetch(figmaUrl, postInit())
      expect(okRes.status).toBe(200)
      expect(relay.isHttpProxyAuthRequired("figma")).toBe(false)
      expect([...relay.getAuthRequiredHttpProxies()]).toEqual([])
      expect(events).toEqual([
        { name: "figma", authRequired: true },
        { name: "figma", authRequired: false },
      ])

      // Plain 401 without WWW-Authenticate:
      // - target with NO Authorization header -> marked authRequired
      // - target WITH static Authorization header -> NOT marked authRequired
      mode = "401-plain"
      await fetch(staticAuthedUrl, postInit())
      expect(relay.isHttpProxyAuthRequired("static-authed")).toBe(false)
      await fetch(figmaUrl, postInit())
      expect(relay.isHttpProxyAuthRequired("figma")).toBe(true)

      // syncHttpProxies pruning clears removed server from authRequired.
      relay.syncHttpProxies(new Set(["static-authed"]))
      expect(relay.isHttpProxyAuthRequired("figma")).toBe(false)
      expect(events.at(-1)).toEqual({ name: "figma", authRequired: false })

      // unregisterHttpProxy also clears authRequired.
      mode = "401-www-auth"
      await fetch(staticAuthedUrl, postInit())
      expect(relay.isHttpProxyAuthRequired("static-authed")).toBe(true)
      relay.unregisterHttpProxy("static-authed")
      expect(relay.isHttpProxyAuthRequired("static-authed")).toBe(false)
      expect(events.at(-1)).toEqual({ name: "static-authed", authRequired: false })
    } finally {
      await relay.stop()
      await upstream.close()
    }
  })
})
