import { expect, spyOn, test } from "bun:test"
import { spawnSync } from "node:child_process"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { buildAgySpawnArgs, buildAgySpawnCommand, buildModelCatalog, isModeAck } from "../src/acp-client.js"
import { acpEditDiffs } from "../src/acp-edit-diff.js"

const fakeAgy = String.raw`#!/usr/bin/env node
const fs = require("node:fs")
const readline = require("node:readline")

fs.writeFileSync("agy.pid", String(process.pid))
const scenario = process.env.FAKE_AGY_LIFECYCLE_SCENARIO
if (scenario.startsWith("fork-")) {
  const lines = readline.createInterface({ input: process.stdin })
  lines.on("line", (line) => {
    const { id, method, params } = JSON.parse(line)
    const wireName = scenario === "fork-snake" ? "session_capabilities" : "sessionCapabilities"
    let response
    if (method === "initialize") {
      response = { result: { agentCapabilities: {
        [wireName]: { fork: scenario === "fork-invalid" ? false : {} },
        ...(scenario === "fork-camel" ? { _meta: { antigravity: { systemPrompt: { append: true } } } } : {}),
      } } }
    } else if (method === "session/fork" && params.sessionId === "parent") {
      response = { result: { sessionId: "child", _meta: { antigravity: { tier: { name: "Ultra" } } }, params } }
    } else {
      response = { error: { code: -32002, message: "Session not found" } }
    }
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id, ...response }) + "\n")
  })
} else if (scenario === "mode-acks") {
  const lines = readline.createInterface({ input: process.stdin })
  lines.on("line", (line) => {
    const { id, params } = JSON.parse(line)
    const modes = { default: {}, plan: { currentModeId: "auto" }, auto: null }
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id, result: modes[params.modeId] }) + "\n")
  })
} else if (scenario === "invalid-frames") {
  const lines = readline.createInterface({ input: process.stdin })
  let first = true
  lines.on("line", (line) => {
    const { id, method } = JSON.parse(line)
    if (first) {
      process.stdout.write('null\n[]\n"str"\nnot JSON\n')
      first = false
    }
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id, result: method }) + "\n")
  })
} else {
  if (scenario.startsWith("epipe")) fs.closeSync(0)
  if (scenario === "concurrent" || scenario === "immediate") process.on("SIGTERM", () => {})
  process.stdout.write(JSON.stringify({
    jsonrpc: "2.0",
    method: "session/update",
    params: { sessionId: "fake", update: { sessionUpdate: "ready", pid: process.pid } },
  }) + "\n")
  setInterval(() => {}, 60_000)
}
`

// Run in an isolated Node host: bad frames used to crash it, and Bun 1.4.4
// doesn't reliably emit the stdin error event when the child closes its pipe.
const nodeHost = String.raw`
import assert from "node:assert/strict"
import path from "node:path"
import { AcpProcess, isAcpSessionNotFound } from "./acp-client.mjs"

const scenario = process.env.FAKE_AGY_LIFECYCLE_SCENARIO
let reportReady, reportExit
const ready = new Promise((resolve) => { reportReady = resolve })
const exited = new Promise((resolve) => { reportExit = resolve })
const proc = new AcpProcess({
  cwd: process.cwd(),
  binaryPath: path.resolve("fake-agy.cjs"),
  onUpdate: (_sid, update) => reportReady(update.pid),
  onExit: (_code, signal) => reportExit(signal),
})

const assertGone = (pid) => assert.throws(() => process.kill(pid, 0), { code: "ESRCH" })
try {
  if (scenario.startsWith("fork-")) {
    assert.equal(proc.supportsSessionFork(), false)
    await proc.initialize()
    assert.equal(proc.supportsSessionFork(), scenario !== "fork-invalid")
    const { sessionId, params } = await proc.forkSession({
      sessionId: "parent", cwd: "child-dir", mcpServers: [], systemPromptAppend: " open code ",
    })
    assert.equal(sessionId, "child")
    assert.equal(proc.planTier, "Ultra")
    assert.deepEqual(params, {
      sessionId: "parent", cwd: "child-dir", mcpServers: [],
      ...(scenario === "fork-camel" ? { _meta: { antigravity: { systemPrompt: { append: "open code" } } } } : {}),
    })
    await assert.rejects(proc.forkSession({ sessionId: "unknown", cwd: "child-dir" }), isAcpSessionNotFound)
  } else if (scenario === "mode-acks") {
    assert.deepEqual(await proc.setMode("fake", "default"), {})
    await assert.rejects(proc.setMode("fake", "plan"), { name: "AcpModeAckError" })
    await assert.rejects(proc.setMode("fake", "auto"), { name: "AcpModeAckError" })
  } else if (scenario === "invalid-frames") {
    assert.equal(await proc.request("first", {}, 1_000), "first")
    assert.equal(await proc.request("second", {}, 1_000), "second")
  } else {
    const pid = await ready
    if (scenario.startsWith("epipe")) {
      await assert.rejects(proc.request("write-to-closed-stdin", {}, 1_000), { code: "EPIPE" })
      assert.equal(proc.isClosed, true)
      if (scenario === "epipe-self-cleanup") {
        await exited
        assertGone(pid)
      }
      await proc.dispose()
      assertGone(pid)
    } else if (scenario === "concurrent") {
      const disposal = proc.dispose().then(() => assertGone(pid))
      const concurrentDisposal = proc.dispose().then(() => assertGone(pid))
      await Promise.all([disposal, concurrentDisposal])
      assert.equal(await exited, "SIGKILL")
    } else {
      proc.killImmediate()
      await proc.dispose()
      assertGone(pid)
      assert.equal(await exited, "SIGKILL")
    }
  }
} finally {
  await proc.dispose()
}
`

async function runNodeScenario(scenario: string): Promise<void> {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "acp-process-lifecycle-"))
  const pidFile = path.join(cwd, "agy.pid")
  let passed = false
  try {
    const built = await Bun.build({
      entrypoints: [path.join(import.meta.dir, "../src/acp-client.ts")],
      format: "esm",
      target: "node",
      write: false,
    })
    fs.writeFileSync(path.join(cwd, "acp-client.mjs"), await built.outputs[0].text())
    fs.writeFileSync(path.join(cwd, "host.mjs"), nodeHost)
    fs.writeFileSync(path.join(cwd, "fake-agy.cjs"), fakeAgy, { mode: 0o755 })
    const result = spawnSync("node", ["host.mjs"], {
      cwd,
      env: { ...process.env, FAKE_AGY_LIFECYCLE_SCENARIO: scenario },
      encoding: "utf8",
      timeout: 4_000,
    })
    if (result.error || result.status !== 0) {
      throw new Error(`Node host failed (${scenario}, ${result.signal ?? result.status}):\n${result.stderr}`, {
        cause: result.error,
      })
    }
    passed = true
  } finally {
    try {
      if (!passed && fs.existsSync(pidFile)) {
        const pid = Number(fs.readFileSync(pidFile, "utf8"))
        try {
          process.kill(pid, "SIGKILL")
        } catch (err) {
          if ((err as NodeJS.ErrnoException).code !== "ESRCH") throw err
        }
      }
    } finally {
      fs.rmSync(cwd, { recursive: true, force: true })
    }
  }
}

test.skipIf(process.platform === "win32")("ignores invalid ACP frames and routes later responses", async () => {
  await runNodeScenario("invalid-frames")
})

for (const scenario of ["fork-camel", "fork-snake", "fork-invalid"]) {
  test.skipIf(process.platform === "win32")(`decodes ACP fork capabilities and wire responses (${scenario})`, async () => {
    await runNodeScenario(scenario)
  })
}

test.skipIf(process.platform === "win32")("dispose reaps a live child after stdin emits EPIPE", async () => {
  await runNodeScenario("epipe-dispose")
})

test.skipIf(process.platform === "win32")("stdin EPIPE starts cleanup without a dispose call from the bridge", async () => {
  await runNodeScenario("epipe-self-cleanup")
})

test.skipIf(process.platform === "win32")("both concurrent disposals wait for a SIGTERM-resistant child to exit", async () => {
  await runNodeScenario("concurrent")
})

test.skipIf(process.platform === "win32")("dispose waits for cleanup already started by killImmediate", async () => {
  await runNodeScenario("immediate")
})

test("model variants belong to the longest matching model ID without reordering models", () => {
  const flash = "gemini-3-flash"
  const lite = `${flash}-lite`
  const catalog = buildModelCatalog({
    models: {
      availableModels: [flash, `${flash}-high`, `${lite}-high`, `${lite}-minimal`].map((modelId) => ({ modelId })),
    },
    configOptions: [
      { id: "model", options: [{ value: flash }, { value: lite }] },
      { id: "thought_level", options: [{ value: "high" }, { value: "lite-high" }] },
    ],
  })
  expect(catalog.map(({ id, variants }) => ({ id, variants }))).toEqual([
    { id: flash, variants: [{ id: "high", acpModelId: `${flash}-high`, thoughtLevel: "high" }] },
    {
      id: lite,
      variants: [
        { id: "high", acpModelId: `${lite}-high`, thoughtLevel: "high" },
        { id: "minimal", acpModelId: `${lite}-minimal`, thoughtLevel: "minimal" },
      ],
    },
  ])
})

test("Windows batch launch quotes paths, preserves literal percent signs, and disables delayed expansion", () => {
  const binary = String.raw`C:\Program Files (x86)\agy & tools\agy.CMD`
  const dir = "C:\\repo %PATH%! & more\\"
  const env = {
    ComSpec: String.raw`C:\Windows\System32\cmd.exe`,
    agy_acp_literal_percent: "wrong",
    OTHER: "kept",
  }
  const args = buildAgySpawnArgs({ extraDirs: [dir] })
  const launch = buildAgySpawnCommand(binary, args, env, "win32")
  expect(launch).toEqual({
    command: env.ComSpec,
    args: [
      "/d",
      "/v:off",
      "/s",
      "/c",
      String.raw`""C:\Program Files (x86)\agy & tools\agy.CMD" "acp" "--stdio" "--process-per-session" "--disable-telemetry" "--add-dir" "C:\repo %AGY_ACP_LITERAL_PERCENT%PATH%AGY_ACP_LITERAL_PERCENT%! & more\\""`,
    ],
    env: { ComSpec: env.ComSpec, AGY_ACP_LITERAL_PERCENT: "%", OTHER: "kept" },
    windowsVerbatimArguments: true,
  })
  expect(buildAgySpawnCommand("agy.bat", args, {}, "win32").command).toBe("cmd.exe")
  for (const invalid of ['a"b', "a\rb", "a\nb", "a\0b"]) {
    expect(() => buildAgySpawnCommand(binary, [invalid], env, "win32")).toThrow("Invalid character")
  }
})

test("native Windows binaries and non-Windows launches keep a direct argument vector", () => {
  const args = buildAgySpawnArgs({ extraDirs: ["/path with spaces"] })
  const env = { OTHER: "kept" }
  expect(buildAgySpawnCommand("agy.exe", args, env, "win32")).toEqual({
    command: "agy.exe",
    args,
    env,
    windowsVerbatimArguments: false,
  })
  expect(buildAgySpawnCommand("/local/agy.cmd", args, env, "darwin")).toEqual({
    command: "/local/agy.cmd",
    args,
    env,
    windowsVerbatimArguments: false,
  })
})

test("diffs share one time budget and retain unpatched entries in order", () => {
  let now = 1_000
  const clock = spyOn(Date, "now").mockImplementation(() => now)
  try {
    const diffs = acpEditDiffs([
      { type: "diff", path: "first.txt", oldText: "before\n", newText: "after\n" },
      {
        type: "diff",
        path: "second.txt",
        oldText: "second before\n",
        get newText() {
          now += 100
          return "second after\n"
        },
      },
      { type: "diff", path: "third.txt", newText: "third after\n" },
    ])
    expect(diffs[0].patch).toContain("-before\n+after\n")
    expect(diffs.slice(1)).toEqual([
      { file: "second.txt", before: "second before\n", after: "second after\n", patch: undefined },
      { file: "third.txt", before: "", after: "third after\n", patch: undefined },
    ])
  } finally {
    clock.mockRestore()
  }
})


test.skipIf(process.platform === "win32")("set_mode validates acknowledgement on the ACP wire", async () => {
  await runNodeScenario("mode-acks")
})

test("mode acknowledgement accepts an empty object but not conflicting or invalid replies", () => {
  expect(isModeAck({}, "default")).toBe(true)
  expect(isModeAck({ currentModeId: "plan", modes: { currentModeId: "plan" } }, "plan")).toBe(true)
  for (const value of [undefined, null, [], "plan", { currentModeId: null }, { modeId: "auto" },
    { currentModeId: "plan", modes: { currentModeId: "default" } }]) {
    expect(isModeAck(value, "plan")).toBe(false)
  }
})
