import type {
  LanguageModelV3Prompt,
  LanguageModelV3ToolResultOutput,
} from "@ai-sdk/provider"
import { isAcpSessionNotFound, type AcpContentBlock } from "./acp-client.js"
import type { McpToolResultContentBlock } from "./mcp-relay.js"

export const ACP_PROVIDER_ID = "antigravity-acp"
/** Metadata source for synthetic /agy-* notices stripped from model history. */
export const ACP_NOTICE_METADATA_SOURCE = "antigravity-acp-notice"

/**
 * Exact text markers OpenCode's AI SDK adapter emits when lifting `image/*` or
 * `application/pdf` attachments out of a `role: "tool"` result into a synthetic
 * trailing `role: "user"` message.
 */
export const OPENCODE_TOOL_MEDIA_USER_PREFIX = "Attached media from tool result:"
export const OPENCODE_TOOL_MEDIA_PLACEHOLDER = "Media attached in the following user message."

export const UNSAFE_INTERNAL_SIGNATURE = /\bsession_move\b|tools\.opencode\./i

export const API_ERROR_ABORT_PATTERN =
  /API error \(attempt \d+\)|RESOURCE_EXHAUSTED|Individual quota reached|5-hour usage limit|\busage limit reached\b|\(code 429\)|\(code 403\)|PERMISSION_DENIED/i

export const TRANSIENT_NOT_FOUND_404_PATTERN =
  /NOT_FOUND\s*\(code\s*404\):\s*Requested entity was not found/i

export const TRAJECTORY_DESYNC_ERROR_PATTERN =
  /agent executor error:.*expected (?:pending )?tool step at index \d+/i

/**
 * `agy acp` emits synthetic upstream/executor error notices into
 * `agent_message_chunk` as standalone column-0 `\n⚠ %s\n` lines (or, in older
 * builds/fixtures, a standalone `API error (attempt N): ...` chunk). Normal LLM
 * prose/code/tables often discuss `(code 403)`, `PERMISSION_DENIED`,
 * `RESOURCE_EXHAUSTED`, etc., so streaming chunks must NOT be matched with an
 * unanchored substring regex.
 */
const AGY_WARNING_LINE_RE = /^⚠\uFE0F?\s+(.+)$/
const AGY_BARE_API_ERROR_PREFIX_RE = /^API error \(attempt \d+\):/i
const CODE_FENCE_LINE_RE = /^[ \t]{0,3}(`{3,}|~{3,})/
const MAX_TRACKED_LINE_PREFIX = 64

export interface StreamTextState {
  midLine: boolean
  inCodeFence: boolean
  fenceChar: string
  fenceLen: number
  linePrefix: string
}

export function createStreamTextState(): StreamTextState {
  return {
    midLine: false,
    inCodeFence: false,
    fenceChar: "",
    fenceLen: 0,
    linePrefix: "",
  }
}

function updateFenceForLine(
  line: string,
  state: { inCodeFence: boolean; fenceChar: string; fenceLen: number },
): boolean {
  const match = CODE_FENCE_LINE_RE.exec(line)
  if (!match) return false
  const marker = match[1]
  if (!state.inCodeFence) {
    // CommonMark: backtick fence info strings cannot contain backticks.
    if (marker[0] === "`" && line.slice(match[0].length).includes("`")) {
      return false
    }
    state.inCodeFence = true
    state.fenceChar = marker[0]
    state.fenceLen = marker.length
    return true
  }
  if (
    (!state.fenceChar || (marker[0] === state.fenceChar && marker.length >= state.fenceLen)) &&
    /^\s*$/.test(line.slice(match[0].length))
  ) {
    state.inCodeFence = false
    state.fenceChar = ""
    state.fenceLen = 0
    return true
  }
  return false
}

export function advanceStreamTextState(state: StreamTextState, text: string): void {
  if (!text) return
  const parts = text.split(/\r?\n/)
  if (parts.length === 1) {
    if (state.linePrefix.length < MAX_TRACKED_LINE_PREFIX) {
      state.linePrefix = (state.linePrefix + parts[0]).slice(0, MAX_TRACKED_LINE_PREFIX)
    }
    state.midLine = true
    return
  }

  const firstCompleted = state.midLine ? state.linePrefix + parts[0] : parts[0]
  updateFenceForLine(firstCompleted, state)

  for (let i = 1; i < parts.length - 1; i++) {
    updateFenceForLine(parts[i], state)
  }

  const tail = parts[parts.length - 1]
  if (tail.length === 0) {
    state.midLine = false
    state.linePrefix = ""
  } else {
    state.midLine = true
    state.linePrefix = tail.slice(0, MAX_TRACKED_LINE_PREFIX)
  }
}

function findAgyWarningLine(
  text: string,
  pattern: RegExp,
  ctx?: Readonly<StreamTextState>,
): string | undefined {
  if (!text) return undefined
  const lines = text.split(/\r?\n/)
  const wasInFenceBeforeChunk = Boolean(ctx?.inCodeFence)
  const fenceState = {
    inCodeFence: wasInFenceBeforeChunk,
    fenceChar: ctx?.fenceChar ?? "",
    fenceLen: ctx?.fenceLen ?? 0,
  }

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i]
    const isMidLine = i === 0 && Boolean(ctx?.midLine)
    const effectiveLine = isMidLine ? (ctx?.linePrefix ?? "") + rawLine : rawLine

    // Only treat the last segment as a completed fence line when followed by a newline,
    // or when checking standalone non-midLine lines.
    const isCompletedLine = i < lines.length - 1 || !isMidLine
    if (isCompletedLine && updateFenceForLine(effectiveLine, fenceState)) {
      continue
    }

    if (isMidLine) continue

    // Inside an unclosed code fence, only accept `agy`'s exact leading-newline
    // synthetic injection (`\n⚠ ...` where the chunk starts with a newline
    // immediately before `⚠ ` and carries no subsequent fence line). Normal code
    // lines streamed after an opening fence (`"```\n"` then `"⚠ ...\n"`) are
    // ignored.
    const isLeadingNewlineAgyNotice =
      wasInFenceBeforeChunk &&
      i === 1 &&
      lines[0] === "" &&
      lines.slice(i + 1).every((l) => !CODE_FENCE_LINE_RE.test(l))
    if (fenceState.inCodeFence && !isLeadingNewlineAgyNotice) continue

    const warnMatch = AGY_WARNING_LINE_RE.exec(rawLine)
    if (warnMatch && pattern.test(warnMatch[1])) {
      return rawLine.trim()
    }
  }
  return undefined
}

/**
 * Extracts an `agy`-injected upstream API/quota error notice from a streaming
 * `agent_message_chunk` (or stored assistant message) while ignoring normal
 * LLM prose, code blocks, tables, or inline quotes that merely mention error
 * codes such as `(code 403)` or `PERMISSION_DENIED`.
 */
export function extractUpstreamApiErrorChunk(
  text: string,
  ctx?: Readonly<StreamTextState>,
): string | undefined {
  const warnLine = findAgyWarningLine(text, API_ERROR_ABORT_PATTERN, ctx)
  if (warnLine) return warnLine

  // Compatibility for standalone `API error (attempt N): ...` notices without
  // a `⚠` prefix (older `agy` builds or test fixtures).
  const startsMidLine = Boolean(ctx?.midLine) && !/^\r?\n/.test(text)
  if (ctx?.inCodeFence || startsMidLine) return undefined
  const trimmed = text.trim()
  if (
    trimmed.length > 0 &&
    !trimmed.includes("```") &&
    !trimmed.includes("\n\n") &&
    AGY_BARE_API_ERROR_PREFIX_RE.test(trimmed) &&
    API_ERROR_ABORT_PATTERN.test(trimmed)
  ) {
    return trimmed
  }
  return undefined
}

const AGY_BARE_NOT_FOUND_404_RE =
  /^NOT_FOUND\s*\(code\s*404\):\s*Requested entity was not found\.?$/i
const AGY_BARE_TRAJECTORY_DESYNC_RE =
  /^agent executor error:.*expected (?:pending )?tool step at index \d+/i

/**
 * Detects an `agy`-injected transient `NOT_FOUND (code 404)` warning chunk
 * without matching model prose/code discussing 404 errors.
 */
export function isTransientNotFound404Chunk(
  text: string,
  ctx?: Readonly<StreamTextState>,
): boolean {
  if (findAgyWarningLine(text, TRANSIENT_NOT_FOUND_404_PATTERN, ctx)) return true
  const startsMidLine = Boolean(ctx?.midLine) && !/^\r?\n/.test(text)
  if (ctx?.inCodeFence || startsMidLine) return false
  return AGY_BARE_NOT_FOUND_404_RE.test(text.trim())
}

/**
 * Extracts an `agy`-injected trajectory desync warning chunk without matching
 * model prose/code discussing executor errors.
 */
export function extractTrajectoryDesyncChunk(
  text: string,
  ctx?: Readonly<StreamTextState>,
): string | undefined {
  const warnLine = findAgyWarningLine(text, TRAJECTORY_DESYNC_ERROR_PATTERN, ctx)
  if (warnLine) return warnLine
  const startsMidLine = Boolean(ctx?.midLine) && !/^\r?\n/.test(text)
  if (ctx?.inCodeFence || startsMidLine) return undefined
  const trimmed = text.trim()
  if (
    trimmed.length > 0 &&
    !trimmed.includes("```") &&
    !trimmed.includes("\n\n") &&
    AGY_BARE_TRAJECTORY_DESYNC_RE.test(trimmed)
  ) {
    return trimmed
  }
  return undefined
}

function truncateText(text: string, maxLen = 6000): string {
  if (text.length <= maxLen) return text
  return `${text.slice(0, maxLen)}\n... [truncated ${text.length - maxLen} chars]`
}

function stringifyCompact(value: unknown, maxLen = 2000): string {
  if (typeof value === "string") return truncateText(value, maxLen)
  try {
    return truncateText(JSON.stringify(value), maxLen)
  } catch {
    return truncateText(String(value), maxLen)
  }
}

function summarizeToolResultValue(result: any): string {
  if (!result || typeof result !== "object") return stringifyCompact(result)
  if (result.type === "content" && Array.isArray(result.value)) {
    return result.value
      .map((item: any) =>
        item?.type === "text"
          ? String(item.text ?? "")
          : `[file ${item?.mime ?? ""} ${item?.name ?? ""}]`,
      )
      .join("\n")
  }
  if ("value" in result) return stringifyCompact(result.value, 6000)
  return stringifyCompact(result, 6000)
}

/**
 * Rewrites Antigravity providerExecuted (hosted) tool calls/results into plain text blocks
 * when a non-Antigravity model runs next, preventing Anthropic/OpenAI protocol serializers
 * from rejecting unfamiliar server-executed tool names.
 */
export function sanitizeForNonAcpModel(messages: any[]): void {
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]
    if (!msg || !Array.isArray(msg.content)) continue

    let changed = false
    const nextContent: any[] = []
    for (const part of msg.content) {
      if (!part || typeof part !== "object") {
        nextContent.push(part)
        continue
      }

      if (part.type === "compaction") {
        changed = true
        nextContent.push({
          type: "text",
          text: part.text
            ? `[Prior conversation summary]\n${String(part.text)}`
            : "[Prior conversation checkpoint]",
        })
        continue
      }

      if (part.type === "effort") {
        changed = true
        continue
      }

      if (msg.role === "assistant") {
        const toolName = String(part.name ?? part.toolName ?? "")
        const isAcpHosted =
          (part.type === "tool-call" || part.type === "tool-result") &&
          part.providerExecuted === true &&
          (Boolean(part.providerMetadata?.[ACP_PROVIDER_ID]) ||
            part.providerOptions?.[ACP_PROVIDER_ID]?.acp === true ||
            toolName.startsWith("acp_"))

        if (isAcpHosted) {
          changed = true
          if (part.type === "tool-call") {
            nextContent.push({
              type: "text",
              text: `[Antigravity tool call \`${toolName}\`: ${stringifyCompact(part.input, 1200)}]`,
            })
          } else {
            nextContent.push({
              type: "text",
              text: `[Antigravity tool \`${toolName}\` result: ${summarizeToolResultValue(part.result)}]`,
            })
          }
          continue
        }
      }

      nextContent.push(part)
    }

    if (changed) {
      const merged = mergeAdjacentTextParts(nextContent)
      messages[i] =
        merged.length > 0
          ? { ...msg, content: merged }
          : {
              ...msg,
              content: [{
                type: "text",
                text: msg.role === "assistant" ? "[Antigravity turn completed]" : "[Checkpoint]",
              }],
            }
    }
  }
}

/**
 * Rewrites native compaction parts, effort parts, and provider media refs before
 * OpenCode's AI SDK adapter serializes history into LanguageModelV3Prompt.
 */
export function sanitizeForAcpModel(messages: any[]): void {
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]
    if (!msg || !Array.isArray(msg.content)) continue

    let changed = false
    const nextContent: any[] = []
    for (const part of msg.content) {
      if (!part || typeof part !== "object") {
        nextContent.push(part)
        continue
      }
      if (part.type === "compaction") {
        changed = true
        nextContent.push({
          type: "text",
          text: part.text
            ? `[Prior conversation summary]\n${String(part.text)}`
            : "[Prior conversation checkpoint]",
        })
        continue
      }
      if (part.type === "effort") {
        changed = true
        continue
      }
      if (part.type === "media" && part.media?.source?.type === "ref") {
        changed = true
        nextContent.push({
          type: "text",
          text: `[Provider media ref ${String(part.media.source.provider ?? "")}:${String(part.media.source.id ?? "")}]`,
        })
        continue
      }
      nextContent.push(part)
    }

    if (changed) {
      const merged = mergeAdjacentTextParts(nextContent)
      messages[i] =
        msg.role === "assistant" && merged.length === 0
          ? { ...msg, content: [{ type: "text", text: "[Prior assistant step]" }] }
          : { ...msg, content: merged }
    }
  }
}

function mergeAdjacentTextParts(parts: any[]): any[] {
  const out: any[] = []
  for (const part of parts) {
    const prev = out[out.length - 1]
    if (
      part?.type === "text" &&
      prev?.type === "text" &&
      !part.providerMetadata &&
      !prev.providerMetadata
    ) {
      out[out.length - 1] = {
        ...prev,
        text: `${prev.text}\n${part.text}`,
      }
    } else {
      out.push(part)
    }
  }
  return out
}

export interface ExtractedToolResult {
  readonly text: string
  readonly content: ReadonlyArray<McpToolResultContentBlock>
  readonly isError: boolean
}

/**
 * Detects the synthetic `role: "user"` message that OpenCode's AI SDK bridge
 * appends immediately after a contiguous `role: "tool"` block whenever a tool
 * result contained `image/*` or `application/pdf` attachments:
 * `{ role: "user", content: [{ type: "text", text: "Attached media from tool result:" }, ...files] }`.
 */
export function isSyntheticToolResultMediaMessage(
  msg: LanguageModelV3Prompt[number] | undefined,
): boolean {
  if (!msg || msg.role !== "user" || !Array.isArray(msg.content) || msg.content.length < 2) {
    return false
  }
  const first = msg.content[0]
  if (!first || first.type !== "text" || first.text !== OPENCODE_TOOL_MEDIA_USER_PREFIX) {
    return false
  }
  for (let i = 1; i < msg.content.length; i++) {
    if (msg.content[i]?.type !== "file") return false
  }
  return true
}

function extractMediaBlocksFromSyntheticUserMessage(
  msg: LanguageModelV3Prompt[number],
): McpToolResultContentBlock[] {
  if (msg.role !== "user" || !Array.isArray(msg.content)) return []
  const out: McpToolResultContentBlock[] = []
  for (let i = 1; i < msg.content.length; i++) {
    const part = msg.content[i]
    if (!part || part.type !== "file") continue
    const b64 = fileDataToBase64(part.data)
    if (part.mediaType.startsWith("image/") && b64) {
      out.push({ type: "image", data: b64, mimeType: part.mediaType })
    } else {
      out.push({
        type: "text",
        text: `[Attached file: ${part.filename ?? "file"} (${part.mediaType})]`,
      })
    }
  }
  return out
}

function summarizeMcpContentBlocksText(blocks: readonly McpToolResultContentBlock[]): string {
  return blocks
    .map((block) =>
      block.type === "text" ? block.text : `[Attachment ${block.mimeType}]`,
    )
    .join("\n")
}

export function extractToolResultsFromPrompt(
  prompt: LanguageModelV3Prompt,
  expectedCallIds: ReadonlySet<string>,
): Map<string, ExtractedToolResult> {
  const results = new Map<string, ExtractedToolResult>()
  const matchedToolPositions = new Map<string, { readonly msgIdx: number; readonly partIdx: number }>()

  for (let i = prompt.length - 1; i >= 0; i--) {
    const msg = prompt[i]
    if (msg.role !== "tool" && msg.role !== "assistant") continue
    for (let partIdx = 0; partIdx < msg.content.length; partIdx++) {
      const part = msg.content[partIdx]
      if (part.type !== "tool-result") continue
      if (!expectedCallIds.has(part.toolCallId) || results.has(part.toolCallId)) continue
      results.set(part.toolCallId, formatToolResultOutput(part.output))
      if (msg.role === "tool") {
        matchedToolPositions.set(part.toolCallId, { msgIdx: i, partIdx })
      }
    }
    if (results.size >= expectedCallIds.size) break
  }

  // Re-attach media that OpenCode's AI SDK adapter lifted out of contiguous
  // `role: "tool"` messages into an immediately following synthetic user message.
  if (matchedToolPositions.size > 0) {
    const blocksByEnd = new Map<
      number,
      Array<{ readonly callId: string; readonly msgIdx: number; readonly partIdx: number }>
    >()
    for (const [callId, pos] of matchedToolPositions) {
      let blockEnd = pos.msgIdx
      while (blockEnd + 1 < prompt.length && prompt[blockEnd + 1].role === "tool") {
        blockEnd++
      }
      const list = blocksByEnd.get(blockEnd) ?? []
      list.push({ callId, msgIdx: pos.msgIdx, partIdx: pos.partIdx })
      blocksByEnd.set(blockEnd, list)
    }

    for (const [blockEnd, entries] of blocksByEnd) {
      const nextMsg = prompt[blockEnd + 1]
      if (!isSyntheticToolResultMediaMessage(nextMsg)) continue
      const mediaBlocks = extractMediaBlocksFromSyntheticUserMessage(nextMsg)
      if (mediaBlocks.length === 0) continue

      // Preserve exact forward prompt order (msgIdx ASC, partIdx ASC) so 1-to-1
      // attribution matches tool order across single or multiple tool messages.
      const orderedCallIds = [...entries]
        .sort((a, b) => a.msgIdx - b.msgIdx || a.partIdx - b.partIdx)
        .map((e) => e.callId)
      const placeholderCallIds = orderedCallIds.filter((id) => {
        const res = results.get(id)
        return res?.text.trim() === OPENCODE_TOOL_MEDIA_PLACEHOLDER
      })

      const attachToCall = (callId: string, extra: readonly McpToolResultContentBlock[]) => {
        const cur = results.get(callId)
        if (!cur || extra.length === 0) return
        const baseBlocks = cur.content.filter(
          (b) => !(b.type === "text" && b.text.trim() === OPENCODE_TOOL_MEDIA_PLACEHOLDER),
        )
        const merged = [...baseBlocks, ...extra]
        results.set(callId, {
          text: summarizeMcpContentBlocksText(merged),
          content: merged,
          isError: cur.isError,
        })
      }

      if (placeholderCallIds.length === 1) {
        attachToCall(placeholderCallIds[0], mediaBlocks)
      } else if (
        placeholderCallIds.length > 1 &&
        placeholderCallIds.length === mediaBlocks.length
      ) {
        for (let k = 0; k < placeholderCallIds.length; k++) {
          attachToCall(placeholderCallIds[k], [mediaBlocks[k]])
        }
      } else if (placeholderCallIds.length > 1) {
        const targetCallId = placeholderCallIds[placeholderCallIds.length - 1]
        for (const siblingId of placeholderCallIds) {
          if (siblingId === targetCallId) continue
          const sibling = results.get(siblingId)
          if (!sibling) continue
          const note = "Media attached in sibling tool result."
          results.set(siblingId, {
            text: note,
            content: [{ type: "text", text: note }],
            isError: sibling.isError,
          })
        }
        attachToCall(targetCallId, mediaBlocks)
      } else if (orderedCallIds.length > 0) {
        attachToCall(orderedCallIds[orderedCallIds.length - 1], mediaBlocks)
      }
    }
  }

  return results
}

/**
 * Returns true when `prompt` contains a non-empty `role: "user"` message AFTER
 * the last message carrying a matched `tool-result` for `expectedCallIds` (for
 * example, when OpenCode delivers a queued `steer` user message at a Code Mode
 * or `ask_question` tool-result boundary).
 *
 * Ignores OpenCode's synthetic tool-result media carrier message immediately
 * following the contiguous `role: "tool"` block so tools returning images do
 * not falsely trigger a steer cancellation.
 */
export function hasTrailingUserMessageAfterToolResults(
  prompt: LanguageModelV3Prompt,
  expectedCallIds: ReadonlySet<string>,
): boolean {
  let lastMatchedIdx = -1
  for (let i = prompt.length - 1; i >= 0; i--) {
    const msg = prompt[i]
    if (msg.role !== "tool" && msg.role !== "assistant") continue
    const hasMatch = msg.content.some(
      (part) => part.type === "tool-result" && expectedCallIds.has(part.toolCallId),
    )
    if (hasMatch) {
      lastMatchedIdx = i
      break
    }
  }
  if (lastMatchedIdx < 0) return false

  let toolBlockEnd = lastMatchedIdx
  if (prompt[lastMatchedIdx].role === "tool") {
    while (toolBlockEnd + 1 < prompt.length && prompt[toolBlockEnd + 1].role === "tool") {
      toolBlockEnd++
    }
  }

  for (let i = toolBlockEnd + 1; i < prompt.length; i++) {
    const msg = prompt[i]
    if (msg.role !== "user" || !Array.isArray(msg.content)) continue
    if (i === toolBlockEnd + 1 && isSyntheticToolResultMediaMessage(msg)) continue
    const hasContent = msg.content.some((part) =>
      part.type === "text" ? part.text.trim().length > 0 : true,
    )
    if (hasContent) return true
  }
  return false
}

function formatToolResultOutput(output: LanguageModelV3ToolResultOutput): ExtractedToolResult {
  switch (output.type) {
    case "text":
      return { text: output.value, content: [{ type: "text", text: output.value }], isError: false }
    case "json": {
      const text = JSON.stringify(output.value)
      return { text, content: [{ type: "text", text }], isError: false }
    }
    case "error-text":
      return { text: output.value, content: [{ type: "text", text: output.value }], isError: true }
    case "error-json": {
      const text = JSON.stringify(output.value)
      return { text, content: [{ type: "text", text }], isError: true }
    }
    case "execution-denied": {
      const text = output.reason
        ? `Tool execution denied: ${output.reason}`
        : "Tool execution denied"
      return { text, content: [{ type: "text", text }], isError: true }
    }
    case "content": {
      const blocks: McpToolResultContentBlock[] = []
      for (const c of output.value) {
        if (c.type === "text") {
          blocks.push({ type: "text", text: c.text })
        } else if (c.type === "image-data" || c.type === "file-data") {
          const b64 = fileDataToBase64(c.data)
          if (c.mediaType.startsWith("image/") && b64) {
            blocks.push({ type: "image", data: b64, mimeType: c.mediaType })
          } else {
            const fname = "filename" in c ? c.filename : undefined
            blocks.push({
              type: "text",
              text: `[Attachment ${c.mediaType}${fname ? `: ${fname}` : ""}]`,
            })
          }
        } else if (c.type === "file-url" || c.type === "image-url") {
          blocks.push({ type: "text", text: `[Attachment URL: ${c.url}]` })
        } else {
          blocks.push({ type: "text", text: "[Attachment]" })
        }
      }
      if (blocks.length === 0) {
        blocks.push({ type: "text", text: "" })
      }
      return {
        text: summarizeMcpContentBlocksText(blocks),
        content: blocks,
        isError: false,
      }
    }
    default: {
      const text = stringifyCompact(output)
      return { text, content: [{ type: "text", text }], isError: false }
    }
  }
}

function hasAcpMarker(msg: LanguageModelV3Prompt[number]): boolean {
  if (msg.role !== "assistant") return false
  const msgOpts = (msg as any).providerOptions
  if (msgOpts && ACP_PROVIDER_ID in msgOpts) return true
  const msgMeta = (msg as any).providerMetadata
  if (msgMeta && ACP_PROVIDER_ID in msgMeta) return true
  return (msg.content as any[]).some((part) => {
    if (!part || typeof part !== "object") return false
    const partOpts = (part as any).providerOptions
    if (partOpts && ACP_PROVIDER_ID in partOpts) return true
    const partMeta = (part as any).providerMetadata
    return !!(partMeta && ACP_PROVIDER_ID in partMeta)
  })
}

function formatMessageForCatchUp(msg: LanguageModelV3Prompt[number]): string {
  if (msg.role === "system") return ""
  const chunks: string[] = []
  for (const part of msg.content) {
    if (part.type === "text") {
      if (part.text.trim()) chunks.push(part.text)
    } else if (part.type === "file") {
      chunks.push(`[file ${part.mediaType}${part.filename ? ` ${part.filename}` : ""}]`)
    } else if (part.type === "tool-call") {
      chunks.push(`[tool-call ${part.toolName}(${stringifyCompact(part.input, 800)})]`)
    } else if (part.type === "tool-result") {
      const formatted = formatToolResultOutput(part.output)
      chunks.push(
        `[tool-result ${part.toolName}${formatted.isError ? " ERROR" : ""}: ${truncateText(formatted.text, 2000)}]`,
      )
    }
  }
  if (chunks.length === 0) return ""
  return `[${msg.role.toUpperCase()}]: ${chunks.join("\n")}`
}

function fileDataToBase64(data: Uint8Array | string | URL): string | undefined {
  if (data instanceof Uint8Array) {
    return Buffer.from(data).toString("base64")
  }
  if (typeof data === "string") {
    // data: URIs carry inline base64 after the marker. The wrapper regex alone
    // is not trusted: the captured payload must itself be valid non-empty
    // base64 (no whitespace, padded length, base64 alphabet only).
    if (data.startsWith("data:")) {
      const match = /^data:[^;]+;base64,(.*)$/s.exec(data)
      if (!match) return undefined
      const payload = match[1]
      if (!payload || payload.length === 0) return undefined
      if (/\s/.test(payload)) return undefined
      if (payload.length % 4 !== 0) return undefined
      if (!/^[A-Za-z0-9+/]*={0,2}$/.test(payload)) return undefined
      return payload
    }
    // Raw inline base64 is also accepted (no URL/path/whitespace, valid
    // alphabet, padded length). Anything else — URLs, filesystem paths,
    // plain strings, refs — falls back to an "[Attached file]" placeholder
    // and is never sent as image bytes.
    if (isInlineBase64(data)) return data
    return undefined
  }
  return undefined
}

/**
 * Conservative inline-base64 test: standard alphabet only, padded length, a
 * minimum size so short ids/tokens never masquerade as images, and no URL,
 * scheme, or whitespace markers anywhere in the string.
 *
 * Real base64-encoded JPEGs start with `/9j/` — a leading `/` alone must NOT
 * reject them. Only known filesystem path prefixes (`/tmp/`, `/var/`,
 * `/home/`, `/Users/`, `/etc/`, `/usr/`, `/opt/`, `./`, `../`, `~/`) plus
 * backslashes still reject; everything else starting with `/` that matches
 * the base64 alphabet is accepted as inline image bytes.
 */
const KNOWN_PATH_PREFIXES = [
  "/tmp/",
  "/var/",
  "/home/",
  "/Users/",
  "/etc/",
  "/usr/",
  "/opt/",
  "./",
  "../",
  "~/",
] as const

function isInlineBase64(data: string): boolean {
  if (data.length < 32 || data.length % 4 !== 0) return false
  if (/\s/.test(data)) return false
  if (data.includes("://")) return false
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(data)) return false
  if (data.includes("\\")) return false
  for (const prefix of KNOWN_PATH_PREFIXES) {
    if (data.startsWith(prefix)) return false
  }
  // Unix-path-shaped strings like `/workspace/assets/screenshots/abcdef` use
  // only path-safe chars and slashes but are not image bytes. A leading `/`
  // with 2+ path-like segments (`[A-Za-z0-9_.-]+`) and no base64-only markers
  // (`=` padding or `+`) is rejected — except real JPEG base64, which starts
  // with `/9j/` and must keep working.
  if (data.startsWith("/") && !data.startsWith("/9j/")) {
    const rest = data.slice(1)
    if (rest.includes("/")) {
      const segments = data.split("/").filter(Boolean)
      if (
        segments.length >= 2 &&
        segments.every((seg) => /^[A-Za-z0-9_.\-]+$/.test(seg)) &&
        !/[+=]/.test(data)
      ) {
        return false
      }
    }
  }
  return /^[A-Za-z0-9+/]*={0,2}$/.test(data)
}

/**
 * Legacy cross-model catch-up builder (pre-Thin mode).
 * @deprecated Strict Thin ACP Mode must use {@link buildThinAcpPromptBlocks} —
 * non-ACP turns are never replayed upstream (see `hasNonAcpAssistantHistory`).
 * Kept only for backward compatibility; not used by the bridge.
 */
export function buildAcpPromptBlocks(
  prompt: LanguageModelV3Prompt,
  options?: { readonly forceFullHistory?: boolean },
): AcpContentBlock[] {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) {
    return [{ type: "text", text: "Continue." }]
  }

  let lastAcpIdx = -1
  if (!options?.forceFullHistory) {
    for (let i = nonSystem.length - 1; i >= 0; i--) {
      if (hasAcpMarker(nonSystem[i])) {
        lastAcpIdx = i
        break
      }
    }
  }

  const unseen = nonSystem.slice(lastAcpIdx + 1)
  if (unseen.length === 0) {
    const tail = nonSystem[nonSystem.length - 1]
    const fallback = formatMessageForCatchUp(tail)
    return [{ type: "text", text: fallback || "Continue." }]
  }

  // Last user message is the active turn trigger; everything in `unseen` before it came from other models
  let lastUserIdx = unseen.length - 1
  while (lastUserIdx >= 0 && unseen[lastUserIdx].role !== "user") {
    lastUserIdx--
  }

  const priorMsgs = lastUserIdx > 0 ? unseen.slice(0, lastUserIdx) : lastUserIdx < 0 ? unseen : []
  const currentUserMsg = lastUserIdx >= 0 ? unseen[lastUserIdx] : undefined

  const blocks: AcpContentBlock[] = []
  const catchUpLines = priorMsgs.map(formatMessageForCatchUp).filter(Boolean)
  if (catchUpLines.length > 0) {
    blocks.push({
      type: "text",
      text: `<conversation_context_from_other_models>\n${catchUpLines.join("\n\n")}\n</conversation_context_from_other_models>\n`,
    })
  }

  if (currentUserMsg) {
    appendUserMessageBlocks(currentUserMsg, blocks)
  }

  if (blocks.length === 0) {
    blocks.push({ type: "text", text: "Continue." })
  }
  return blocks
}

function findTrailingUserMessageRange(
  nonSystem: readonly LanguageModelV3Prompt[number][],
): { readonly startIdx: number; readonly endIdx: number } | undefined {
  let endIdx = nonSystem.length - 1
  while (endIdx >= 0 && nonSystem[endIdx].role !== "user") {
    endIdx--
  }
  if (endIdx < 0) return undefined
  let startIdx = endIdx
  while (startIdx > 0 && nonSystem[startIdx - 1].role === "user") {
    startIdx--
  }
  // If a real user message follows OpenCode's synthetic tool-result media
  // carrier (e.g. steering right after a tool returned an image), skip the
  // carrier so the tool's image isn't re-sent as a duplicate human turn.
  if (
    startIdx < endIdx &&
    startIdx > 0 &&
    nonSystem[startIdx - 1].role === "tool" &&
    isSyntheticToolResultMediaMessage(nonSystem[startIdx])
  ) {
    startIdx++
  }
  return { startIdx, endIdx }
}

function appendUserMessageBlocks(
  msg: LanguageModelV3Prompt[number],
  blocks: AcpContentBlock[],
  options?: {
    readonly stripCompactionCheckpoint?: boolean
    readonly hasSubsequentUserMessage?: boolean
  },
): void {
  if (msg.role !== "user") return
  const parts = msg.content
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i]
    if (part.type === "text") {
      if (part.text.length === 0) continue
      if (options?.stripCompactionCheckpoint) {
        let hasLaterContent = Boolean(options.hasSubsequentUserMessage)
        if (!hasLaterContent) {
          for (let j = i + 1; j < parts.length; j++) {
            const later = parts[j]
            if (later.type === "file" || (later.type === "text" && later.text.trim().length > 0)) {
              hasLaterContent = true
              break
            }
          }
        }
        const stripped = stripLiveSessionCheckpointText(part.text, hasLaterContent)
        if (stripped && stripped.length > 0) {
          blocks.push({ type: "text", text: stripped })
        }
      } else {
        blocks.push({ type: "text", text: part.text })
      }
    } else if (part.type === "file") {
      const b64 = fileDataToBase64(part.data)
      if (part.mediaType.startsWith("image/") && b64) {
        blocks.push({ type: "image", data: b64, mimeType: part.mediaType })
      } else {
        blocks.push({
          type: "text",
          text: `[Attached file: ${part.filename ?? "file"} (${part.mediaType})]`,
        })
      }
    }
  }
}

/**
 * Thin-client prompt builder (ToS-compliant).
 * Sends ONLY the raw latest human turn (including all consecutive trailing
 * `role: "user"` messages since the last assistant/tool message, such as
 * OpenChamber multi-quote synthetic messages, activated skills, or queued
 * follow-ups) to `agy acp` with zero injected OpenCode system prompt, zero
 * `<workspace_tools_bridge>` preamble, and zero OpenCode tool/skill
 * serialization. Antigravity owns its own session history via
 * `session/new` / `session/resume` — never replay non-ACP turns.
 *
 * When `stripCompactionCheckpoint` is true (an already-live native `agy`
 * session receiving a turn right after outer OpenCode compaction), any
 * `<conversation-checkpoint>` summary wrapper is stripped so the live native
 * trajectory is never polluted with duplicate checkpoint text, while newly
 * arrived user/synthetic content inside `<recent-context>` or after the
 * checkpoint tag is preserved verbatim.
 */
export function buildThinAcpPromptBlocks(
  prompt: LanguageModelV3Prompt,
  options?: { readonly stripCompactionCheckpoint?: boolean },
): AcpContentBlock[] {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) {
    return [{ type: "text", text: "Continue." }]
  }
  const range = findTrailingUserMessageRange(nonSystem)
  const blocks: AcpContentBlock[] = []
  if (range) {
    for (let i = range.startIdx; i <= range.endIdx; i++) {
      let hasSubsequentUserMessage = false
      if (options?.stripCompactionCheckpoint) {
        for (let k = i + 1; k <= range.endIdx; k++) {
          const nextMsg = nonSystem[k]
          if (
            nextMsg?.role === "user" &&
            nextMsg.content.some(
              (p) => p.type === "file" || (p.type === "text" && p.text.trim().length > 0),
            )
          ) {
            hasSubsequentUserMessage = true
            break
          }
        }
      }
      appendUserMessageBlocks(nonSystem[i], blocks, {
        stripCompactionCheckpoint: options?.stripCompactionCheckpoint,
        hasSubsequentUserMessage,
      })
    }
  }
  if (blocks.length === 0) {
    blocks.push({ type: "text", text: "Continue." })
  }
  return blocks
}

/**
 * Detects OpenCode session history produced by non-ACP models.
 * In Thin ACP Mode Antigravity owns its own session history, so a thread that
 * already contains non-ACP assistant turns must not be replayed into `agy acp`
 * — the user should start a fresh session or run `/agy-reset`.
 */
export function hasNonAcpAssistantHistory(prompt: LanguageModelV3Prompt): boolean {
  for (const msg of prompt) {
    if (msg.role !== "assistant" || !Array.isArray(msg.content)) continue
    if (msg.content.length === 0 || isLocalStatusMessage(msg)) continue
    if (!hasAcpMarker(msg)) return true
  }
  return false
}

/**
 * Local plugin status/cooldown replies (circuit-open, restart-skip, missing
 * CLI) are emitted by `createImmediateTextStream` with a
 * `{ [ACP_PROVIDER_ID]: { localStatus: true } }` marker. They are neither ACP
 * turns nor foreign model turns and must be skipped when scanning history.
 */
export function isLocalStatusMessage(msg: LanguageModelV3Prompt[number]): boolean {
  const check = (holder: any): boolean => {
    if (!holder || typeof holder !== "object") return false
    const meta = holder.providerMetadata?.[ACP_PROVIDER_ID] ?? holder.providerOptions?.[ACP_PROVIDER_ID]
    return !!meta && typeof meta === "object" && (meta as any).localStatus === true
  }
  if (check(msg)) return true
  if (check((msg as any).providerOptions)) return true
  if (check((msg as any).providerMetadata)) return true
  const content = (msg as any).content
  if (Array.isArray(content)) {
    for (const part of content) {
      if (!part || typeof part !== "object") continue
      if (check(part)) return true
    }
  }
  return false
}

/**
 * T3-Code-style `create_with_handoff` detector.
 * Returns true only when there are UNSEEN non-ACP assistant turns since the
 * last ACP turn (i.e. the user switched to a normal model and back).
 * Normal ACP-to-ACP flow (only ACP assistant turns + latest user) returns false.
 *
 * Local plugin status replies (`localStatus: true`) are skipped entirely:
 * they are neither a completed ACP handoff checkpoint nor a foreign model turn.
 */
export function hasUnseenNonAcpAssistantHistory(prompt: LanguageModelV3Prompt): boolean {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) return false
  let lastAcpIdx = -1
  for (let i = nonSystem.length - 1; i >= 0; i--) {
    const msg = nonSystem[i] as any
    if (isLocalStatusMessage(msg)) continue
    if (hasAcpMarker(nonSystem[i])) {
      lastAcpIdx = i
      break
    }
  }
  const unseen = nonSystem.slice(lastAcpIdx + 1)
  for (const msg of unseen) {
    if (isLocalStatusMessage(msg as any)) continue
    if (msg.role !== "assistant" || !Array.isArray(msg.content)) continue
    if (msg.content.length === 0) continue
    if (!hasAcpMarker(msg)) return true
  }
  return false
}

export const TEXT_ONLY_HANDOFF_HEADER =
  "Historical conversation context (plain text only; not a new request; native tool/reasoning state is not replayed):"

/** Appended when a single over-budget history line must be cut to fit. */
const HANDOFF_TRUNCATION_MARKER = "\n... [truncated]"

function extractHistoryText(msg: LanguageModelV3Prompt[number]): string {
  const chunks: string[] = []
  for (const part of msg.content) {
    if (!part || typeof part !== "object") continue
    if (part.type === "text" && typeof (part as any).text === "string" && (part as any).text.trim()) {
      chunks.push((part as any).text.trim())
    }
    // Deliberately dropped: file, image, tool-call, tool-result, reasoning,
    // and any other non-text parts (no tool/reasoning replay, no attachments).
  }
  return chunks.join("\n").trim()
}

/**
 * T3-Code-style `create_with_handoff` prompt builder (v0.2.0).
 * Plain-text-only handoff: ONLY `[Historical user]` / `[Historical assistant]`
 * text turns (capped at `maxChars`, default 16,000), dropping all reasoning,
 * tool calls, tool results, schemas, todos, and approvals — followed by the
 * latest raw user prompt + attachments. Zero `<workspace_tools_bridge>`,
 * zero OpenCode system prompt, zero tool schema injection.
 */
export function buildTextOnlyHandoffPromptBlocks(
  prompt: LanguageModelV3Prompt,
  options?: { readonly maxChars?: number; readonly activeUserCount?: number },
): AcpContentBlock[] {
  const maxChars = options?.maxChars ?? 16_000
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) {
    return [{ type: "text", text: "Continue." }]
  }
  const range = findTrailingUserMessageRange(nonSystem)
  const activeStart = range && options?.activeUserCount
    ? Math.max(range.startIdx, range.endIdx - options.activeUserCount + 1)
    : range?.startIdx
  const priorMsgs = activeStart === undefined ? [] : nonSystem.slice(0, activeStart)

  const lines: string[] = []
  for (const msg of priorMsgs) {
    if (msg.role !== "user" && msg.role !== "assistant") continue
    // Local plugin status/cooldown notices are harness output, not conversation
    // history — never send them upstream as `[Historical assistant]` lines.
    if (isLocalStatusMessage(msg as any)) continue
    // OpenCode's synthetic tool-result media carrier only holds attachments
    // for a dropped tool-result; don't replay its bare prefix as a user turn.
    if (isSyntheticToolResultMediaMessage(msg)) continue
    const text = extractHistoryText(msg)
    if (!text) continue
    lines.push(msg.role === "user" ? `[Historical user]: ${text}` : `[Historical assistant]: ${text}`)
  }

  // Newest-first budget: drop oldest lines first so the most recent context survives.
  // The header line is framing overhead reserved up front (the "\n\n"
  // separators and trailing newline are already counted by the +2 per line
  // below), so the entire historical block (excluding the latest user prompt)
  // never exceeds maxChars. The truncation marker length is reserved too.
  const framingOverhead = TEXT_ONLY_HANDOFF_HEADER.length
  const budget = Math.max(0, maxChars - framingOverhead)
  let total = lines.reduce((sum, l) => sum + l.length + 2, 0)
  while (lines.length > 1 && total > budget) {
    const dropped = lines.shift()!
    total -= dropped.length + 2
  }
  if (lines.length === 1 && lines[0].length + 2 > budget) {
    if (budget <= HANDOFF_TRUNCATION_MARKER.length + 2) {
      lines.length = 0
    } else {
      lines[0] = `${lines[0].slice(0, budget - HANDOFF_TRUNCATION_MARKER.length - 2)}${HANDOFF_TRUNCATION_MARKER}`
    }
  }

  const blocks: AcpContentBlock[] = []
  if (lines.length > 0) {
    blocks.push({
      type: "text",
      text: `${TEXT_ONLY_HANDOFF_HEADER}\n${lines.join("\n\n")}\n`,
    })
  }

  if (range && activeStart !== undefined) {
    for (let i = activeStart; i <= range.endIdx; i++) {
      appendUserMessageBlocks(nonSystem[i], blocks)
    }
  }

  if (blocks.length === 0) {
    blocks.push({ type: "text", text: "Continue." })
  }
  return blocks
}

/**
 * Removes any line matching internal OpenCode signatures from arbitrary text (prompts or tool metadata).
 */
export function stripUnsafeInternalLines(text: string): string {
  return text
    .split(/\r?\n/)
    .filter((line) => !UNSAFE_INTERNAL_SIGNATURE.test(line))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim()
}

/**
 * Detects an OpenCode synthetic auto-resume prompt following a halted API error turn so the
 * bridge does not automatically replay an erroring request on server restart.
 */
export function isSyntheticRestartAfterError(prompt: LanguageModelV3Prompt): boolean {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) return false

  const last = nonSystem[nonSystem.length - 1]
  if (last.role !== "user") return false

  const lastText = last.content
    .filter(
      (p): p is { type: "text"; text: string } =>
        p.type === "text" && typeof p.text === "string",
    )
    .map((p) => p.text)
    .join("\n")

  if (!lastText.includes("The server restarted while you were working.")) return false

  for (let i = nonSystem.length - 2; i >= 0; i--) {
    const msg = nonSystem[i]
    if (msg.role !== "assistant") continue
    const assistantText = msg.content
      .filter(
        (p): p is { type: "text"; text: string } =>
          p.type === "text" && typeof p.text === "string",
      )
      .map((p) => p.text)
      .join("\n")
    return (
      assistantText.includes("Antigravity ACP halted") ||
      Boolean(extractUpstreamApiErrorChunk(assistantText))
    )
  }

  return false
}

const LOCAL_COMPACTION_HEADER =
  "Antigravity ACP maintains its own native conversation context. Local checkpoint of recent turns:"
const LOCAL_COMPACTION_EMPTY_HEADER =
  "Antigravity ACP maintains its own native conversation context."

const CHECKPOINT_OPEN = "<conversation-checkpoint>"
const CHECKPOINT_CLOSE = "</conversation-checkpoint>"
const SUMMARY_OPEN = "<summary>"
const SUMMARY_CLOSE = "</summary>"
const RECENT_CONTEXT_OPEN = "<recent-context>"
const RECENT_CONTEXT_CLOSE = "</recent-context>"
const CHECKPOINT_INTRO_RE =
  /^The following is a summary and serialized record of earlier conversation\.[^\n]*\n*/i

interface ParsedOpenCodeCheckpoint {
  readonly summary: string
  readonly recentContext: string
  readonly trailing: string
}

interface RecentContextEntry {
  readonly role: "user" | "assistant" | "synthetic" | "system"
  readonly text: string
}

function findTagSpan(
  text: string,
  openTag: string,
  closeTag: string,
  allowTruncatedNested: boolean,
): { innerStart: number; innerEnd: number; end: number } | undefined {
  if (!text.startsWith(openTag)) return undefined
  let depth = 1
  let cursor = openTag.length
  while (cursor < text.length) {
    const nextOpen = text.indexOf(openTag, cursor)
    const nextClose = text.indexOf(closeTag, cursor)
    if (nextClose === -1) break
    if (nextOpen !== -1 && nextOpen < nextClose) {
      depth++
      cursor = nextOpen + openTag.length
    } else {
      depth--
      if (depth === 0) {
        return {
          innerStart: openTag.length,
          innerEnd: nextClose,
          end: nextClose + closeTag.length,
        }
      }
      cursor = nextClose + closeTag.length
    }
  }
  // Local compaction can recover legacy nesting whose inner tag was truncated.
  // Live stripping requires a complete wrapper before removing user text.
  if (!allowTruncatedNested) return undefined
  const lastClose = text.lastIndexOf(closeTag)
  if (lastClose >= openTag.length) {
    return {
      innerStart: openTag.length,
      innerEnd: lastClose,
      end: lastClose + closeTag.length,
    }
  }
  return undefined
}

function parseOpenCodeCheckpoint(
  raw: string,
  allowTruncatedNested = false,
): ParsedOpenCodeCheckpoint | undefined {
  const text = raw.trimStart()
  const span = findTagSpan(text, CHECKPOINT_OPEN, CHECKPOINT_CLOSE, allowTruncatedNested)
  if (!span) return undefined

  const trailing = text.slice(span.end).trim()
  const body = text.slice(span.innerStart, span.innerEnd)
    .trimStart()
    .replace(CHECKPOINT_INTRO_RE, "")
    .trimStart()
  const summarySpan = findTagSpan(body, SUMMARY_OPEN, SUMMARY_CLOSE, allowTruncatedNested)
  if (!summarySpan) return undefined
  const summary = body.slice(summarySpan.innerStart, summarySpan.innerEnd).trim()

  // The serialized recent block follows the summary. A literal opening tag
  // inside recent entries or the optional lists after it is just text.
  let recentContext = ""
  const afterSummary = body.slice(summarySpan.end).trimStart()
  if (afterSummary.startsWith(RECENT_CONTEXT_OPEN)) {
    const recentStart = RECENT_CONTEXT_OPEN.length
    const recentClose = afterSummary.indexOf(RECENT_CONTEXT_CLOSE, recentStart)
    if (recentClose === -1) return undefined
    recentContext = afterSummary.slice(recentStart, recentClose).trim()
  }

  return { summary, recentContext, trailing }
}

function parseRecentContextEntries(raw: string): RecentContextEntry[] {
  const lines = raw.replace(/\r\n/g, "\n").split("\n")
  const entries: Array<{ role: RecentContextEntry["role"]; lines: string[] }> = []
  const headerRe =
    /^\[(User|Assistant|Assistant tool call|Tool result|Tool error|Synthetic context|System|Shell)\]: ?(.*)$/
  const skillHeaderRe = /^\[Skill activated: .+\]$/
  for (const line of lines) {
    const match = headerRe.exec(line)
    if (match) {
      const tag = match[1]
      const role: RecentContextEntry["role"] =
        tag === "User"
          ? "user"
          : tag === "Synthetic context"
            ? "synthetic"
            : tag === "System"
              ? "system"
              : "assistant"
      const text = role === "assistant" && tag !== "Assistant" ? line : match[2]
      entries.push({ role, lines: [text] })
    } else if (skillHeaderRe.test(line)) {
      entries.push({ role: "synthetic", lines: [line] })
    } else if (entries.length > 0) {
      // Attachment markers are shared by user messages and tool results.
      // Leave them attached to the entry that owns them.
      entries[entries.length - 1].lines.push(line)
    }
  }
  return entries.map((e) => ({ role: e.role, text: e.lines.join("\n").trim() }))
}

/**
 * Strips OpenCode v2's `<conversation-checkpoint>` wrapper before sending a
 * prompt to an already-live native `agy` session, keeping only newly arrived
 * user/synthetic content (outside the tag or trailing inside `<recent-context>`).
 */
function stripLiveSessionCheckpointText(
  raw: string,
  hasSubsequentUserContent: boolean,
): string | undefined {
  const cp = parseOpenCodeCheckpoint(raw)
  if (!cp) return raw

  if (cp.trailing) return cp.trailing
  if (hasSubsequentUserContent || !cp.recentContext) return undefined

  const entries = parseRecentContextEntries(cp.recentContext)
  const trailingUserContent: string[] = []
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i]
    if (entry.role === "assistant") break
    if ((entry.role === "user" || entry.role === "synthetic") && entry.text) {
      trailingUserContent.unshift(entry.text)
    }
  }
  return trailingUserContent.length > 0 ? trailingUserContent.join("\n\n") : undefined
}

const SANITIZED_COMPACTION_SUMMARY_PREFIX = "[Prior conversation summary]"
const SANITIZED_COMPACTION_CHECKPOINT_TEXT = "[Prior conversation checkpoint]"

function isCompactionOnlyTextPart(raw: string): boolean {
  const trimmed = raw.trim()
  if (!trimmed) return true
  if (
    trimmed === SANITIZED_COMPACTION_CHECKPOINT_TEXT ||
    trimmed.startsWith(`${SANITIZED_COMPACTION_SUMMARY_PREFIX}\n`) ||
    trimmed === SANITIZED_COMPACTION_SUMMARY_PREFIX
  ) {
    return true
  }
  const cp = parseOpenCodeCheckpoint(trimmed)
  if (!cp) return false
  return cp.trailing.length === 0
}

/**
 * Returns true when `prompt` represents a post-compaction continuation whose
 * non-system messages contain only OpenCode's compaction checkpoint wrapper
 * (`<conversation-checkpoint>` or `[Prior conversation summary]` /
 * `[Prior conversation checkpoint]`) with no subsequent real user message or
 * attachment outside the checkpoint.
 */
export function isCompactionCheckpointOnlyPrompt(prompt: LanguageModelV3Prompt): boolean {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) return false
  let sawCheckpoint = false
  for (const msg of nonSystem) {
    if (msg.role !== "user" || !Array.isArray(msg.content)) return false
    for (const part of msg.content) {
      if (part.type === "file") return false
      if (part.type !== "text") return false
      if (!part.text.trim()) continue
      if (!isCompactionOnlyTextPart(part.text)) return false
      sawCheckpoint = true
    }
  }
  return sawCheckpoint
}

/**
 * Returns true when `prompt` contains an OpenCode compaction checkpoint
 * wrapper (`<conversation-checkpoint>` or `[Prior conversation summary]` /
 * `[Prior conversation checkpoint]`) in any user message.
 */
export function hasCompactionCheckpointInPrompt(prompt: LanguageModelV3Prompt): boolean {
  for (const msg of prompt) {
    if (msg.role !== "user" || !Array.isArray(msg.content)) continue
    for (const part of msg.content) {
      if (part.type !== "text") continue
      const trimmed = part.text.trim()
      if (!trimmed) continue
      if (
        trimmed === SANITIZED_COMPACTION_CHECKPOINT_TEXT ||
        trimmed === SANITIZED_COMPACTION_SUMMARY_PREFIX ||
        trimmed.startsWith(`${SANITIZED_COMPACTION_SUMMARY_PREFIX}\n`) ||
        parseOpenCodeCheckpoint(trimmed) !== undefined
      ) {
        return true
      }
    }
  }
  return false
}

function formatRecentContextForCheckpoint(raw: string): string[] {
  const entries = parseRecentContextEntries(raw).filter((entry) => entry.text.length > 0)
  if (entries.length === 0) {
    const trimmed = raw.trim()
    return trimmed ? [trimmed] : []
  }
  return entries.map((e) => {
    const label = e.role === "assistant" ? "[Assistant]" : "[User]"
    return `${label}\n${truncateText(e.text, 4000)}`
  })
}

function stripLocalCompactionBoilerplate(raw: string): string {
  let out = raw.trim()
  // Iteratively peel duplicated local headers and any nested/truncated
  // `<conversation-checkpoint>` wrappers produced by OpenCode v2 or earlier versions.
  for (let depth = 0; depth < 8; depth++) {
    const before = out
    while (out.startsWith(LOCAL_COMPACTION_HEADER)) {
      out = out.slice(LOCAL_COMPACTION_HEADER.length).trim()
    }
    if (out === LOCAL_COMPACTION_EMPTY_HEADER) return ""

    const withoutUserPrefix = out.startsWith("[User]\n") ? out.slice("[User]\n".length).trim() : out
    const cp = parseOpenCodeCheckpoint(withoutUserPrefix, true)
    if (cp) {
      const parts: string[] = []
      if (cp.summary) parts.push(cp.summary)
      if (cp.recentContext) {
        parts.push(...formatRecentContextForCheckpoint(cp.recentContext))
      }
      if (cp.trailing) parts.push(`[User]\n${cp.trailing}`)
      out = parts.join("\n\n").trim()
      continue
    }

    // Handle an unclosed legacy truncated `<conversation-checkpoint>` at the top
    // of an earlier summary so its inner turns still unwrap cleanly.
    if (withoutUserPrefix.startsWith(CHECKPOINT_OPEN)) {
      let inner = withoutUserPrefix.slice(CHECKPOINT_OPEN.length).trim()
      inner = inner.replace(CHECKPOINT_INTRO_RE, "").trim()
      if (inner.startsWith(SUMMARY_OPEN)) {
        inner = inner.slice(SUMMARY_OPEN.length).trim()
      }
      out = inner
      continue
    }

    if (out === before) break
  }
  return out
}

function truncateTextKeepTail(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text
  const omittedApprox = text.length - maxChars
  const marker = `... [truncated ${omittedApprox} earlier chars]\n`
  if (maxChars <= marker.length + 20) {
    return text.slice(text.length - Math.max(0, maxChars))
  }
  const tailBudget = maxChars - marker.length
  let tail = text.slice(text.length - tailBudget)
  const nlIdx = tail.indexOf("\n")
  if (nlIdx > 0 && nlIdx < 200 && nlIdx < tail.length - 100) {
    tail = tail.slice(nlIdx + 1)
  }
  const actualOmitted = text.length - tail.length
  return `... [truncated ${actualOmitted} earlier chars]\n${tail}`
}

/**
 * Builds a deterministic plain-text checkpoint summary for OpenCode's
 * `compaction` hook so outer compaction never injects a synthetic summary turn
 * into the live `agy acp` conversation.
 *
 * Also preserves prior checkpoints (both legacy `part.type === "compaction"`
 * and OpenCode v2's `<conversation-checkpoint>` user text wrapper) without
 * nesting or losing recent turns, and uses a generous default budget (24,000
 * chars) that trims oldest earlier text first (`truncateTextKeepTail`).
 */
export function buildLocalCompactionSummary(
  messages: readonly any[],
  maxChars = 24_000,
): string {
  const turns: Array<{ readonly text: string; readonly isPriorCheckpoint: boolean }> = []
  for (const msg of messages) {
    if (!msg || (msg.role !== "user" && msg.role !== "assistant")) continue
    if (!Array.isArray(msg.content)) continue
    if (msg.role === "assistant" && isLocalStatusMessage(msg)) continue

    const priorCheckpointChunks: string[] = []
    const textChunks: string[] = []
    for (const part of msg.content) {
      if (!part || typeof part !== "object") continue
      if (part.type === "compaction" && typeof part.text === "string") {
        const stripped = stripLocalCompactionBoilerplate(part.text)
        if (stripped) priorCheckpointChunks.push(stripped)
      } else if (part.type === "text" && typeof part.text === "string") {
        const trimmed = part.text.trim()
        if (!trimmed) continue
        const cp = parseOpenCodeCheckpoint(trimmed, true)
        if (cp) {
          const unwrappedSummary = cp.summary ? stripLocalCompactionBoilerplate(cp.summary) : ""
          if (unwrappedSummary) priorCheckpointChunks.push(unwrappedSummary)
          if (cp.recentContext) {
            const recentFormatted = formatRecentContextForCheckpoint(cp.recentContext)
            for (const entry of recentFormatted) {
              const tailSoFar = priorCheckpointChunks[priorCheckpointChunks.length - 1]
              if (tailSoFar && tailSoFar.endsWith(entry)) continue
              priorCheckpointChunks.push(entry)
            }
          }
          if (cp.trailing) textChunks.push(cp.trailing)
        } else {
          textChunks.push(trimmed)
        }
      }
    }

    if (priorCheckpointChunks.length > 0) {
      const priorText = priorCheckpointChunks.join("\n\n").trim()
      const cleanedPrior = UNSAFE_INTERNAL_SIGNATURE.test(priorText)
        ? stripUnsafeInternalLines(priorText)
        : priorText
      if (cleanedPrior) {
        turns.push({ text: cleanedPrior, isPriorCheckpoint: true })
      }
    }

    const text = textChunks.join("\n").trim()
    if (!text) continue

    const cleaned = UNSAFE_INTERNAL_SIGNATURE.test(text) ? stripUnsafeInternalLines(text) : text
    if (!cleaned) continue

    const label = msg.role === "user" ? "[User]" : "[Assistant]"
    turns.push({ text: `${label}\n${truncateText(cleaned, 4000)}`, isPriorCheckpoint: false })
  }

  const header = LOCAL_COMPACTION_HEADER
  if (turns.length === 0) {
    return LOCAL_COMPACTION_EMPTY_HEADER
  }

  const budget = Math.max(200, maxChars - header.length - 4)
  const kept: string[] = []
  let used = 0
  for (let i = turns.length - 1; i >= 0; i--) {
    const entry = turns[i]
    const sep = kept.length > 0 ? 2 : 0
    if (used + sep + entry.text.length > budget) {
      const trimFn = entry.isPriorCheckpoint ? truncateTextKeepTail : truncateText
      if (kept.length === 0) {
        kept.unshift(trimFn(entry.text, budget))
      } else {
        const remaining = budget - used - sep
        if (remaining >= 200) {
          kept.unshift(trimFn(entry.text, remaining))
        }
      }
      break
    }
    kept.unshift(entry.text)
    used += sep + entry.text.length
  }

  return `${header}\n\n${kept.join("\n\n")}`
}

/** Terminal refusal before dispatch: session.generate does not consult the retry hook.
 * Match the AI SDK API-call error shape so OpenCode classifies this as invalid-request.
 */
export class AntigravityAcpAuxiliaryDisabledError extends Error {
  readonly statusCode = 400
  readonly isRetryable = false
  readonly url = "acp://antigravity-acp"
  readonly requestBodyValues = {}

  constructor(readonly requestKind: string, readonly hadSessionID: boolean) {
    super(
      "Antigravity ACP only supports primary requests with a session ID. " +
      "Use a separate authorised model for auxiliary or sessionless generation.",
    )
    this.name = "AntigravityAcpAuxiliaryDisabledError"
    Object.defineProperty(this, Symbol.for("vercel.ai.error.AI_APICallError"), {
      value: true,
      enumerable: false,
    })
  }
}

/**
 * Identifies Antigravity ACP errors that must not be automatically retried by
 * OpenCode's outer retry loop (quota/rate limits, auth/permission denials,
 * missing `agy` binary, or disposed plugin).
 */
export function isNonRetryableAcpError(error: unknown): boolean {
  if (!error) return false
  if (error instanceof AntigravityAcpAuxiliaryDisabledError) return true
  if (isAcpSessionNotFound(error)) return true
  const parts: string[] = []
  if (typeof error === "string") {
    parts.push(error)
  } else if (error instanceof Error) {
    parts.push(error.name, error.message)
  }
  if (typeof error === "object") {
    const obj = error as Record<string, unknown>
    for (const key of ["name", "message", "code", "type", "reason"]) {
      if (typeof obj[key] === "string") parts.push(obj[key] as string)
    }
    if (obj.data && typeof obj.data === "object") {
      const data = obj.data as Record<string, unknown>
      for (const key of ["message", "code", "reason", "statusCode"]) {
        const val = data[key]
        if (typeof val === "string" || typeof val === "number") parts.push(String(val))
      }
    }
    if (typeof obj.statusCode === "number" || typeof obj.status === "number") {
      const code = Number(obj.statusCode ?? obj.status)
      if (code === 429 || code === 403 || code === 401) return true
    }
  }
  const combined = parts.join(" ")
  if (!combined) return false
  return (
    API_ERROR_ABORT_PATTERN.test(combined) ||
    /\(ACP code -32002\)/.test(combined) ||
    /AntigravityAcpAuxiliaryDisabledError|AgyNotFoundError|PluginDisposedError|not found.*agy|ENOENT|quota|rate.?limit|usage.?limit|\b429\b|\b403\b|unauthorized|unauthenticated/i.test(
      combined,
    )
  )
}
