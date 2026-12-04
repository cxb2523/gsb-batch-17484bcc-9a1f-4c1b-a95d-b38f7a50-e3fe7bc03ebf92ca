/*
 * SPDX-License-Identifier: AGPL-3.0-or-later
 * Copyright (C) 2026 Wolfgang Brangl <https://ontheia.ai>
 *
 * This file is part of Ontheia.
 *
 * Ontheia is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * Ontheia is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with Ontheia.  If not, see <https://www.gnu.org/licenses/>.
 *
 * For commercial licensing inquiries, please see LICENSE-COMMERCIAL.md
 * or contact https://ontheia.ai
 */
import { limitError, limitWarning, skippedCallText, wrapUpNotice, type LimitReason } from './run-limits.js';
import { DEFAULT_TOOL_RESULT_MAX_CHARS, capToolText, mcpErrorText, toolResultTruncatedWarning } from './tool-result.js';
import { isPastDeadline } from './approval-clock.js';
import type { Pool, PoolClient } from 'pg';
import Anthropic from '@anthropic-ai/sdk';
import type { OrchestratorService } from '../orchestrator/service.js';
import { loadProviderModel } from '../providers/client.js';
import { extractMetadataString } from '../providers/compat.js';
import { getSystemFlag, getSystemNumber, DEFAULT_MAX_TOOL_CALLS } from './system-flags.js';
import type {
  ChatMessage,
  RunEvent,
  RunRequest,
  RunToolDefinition,
  ToolApprovalMode
} from './types.js';

const DEFAULT_TOOL_LOOP_TIMEOUT_MS = 600000;

export async function runAnthropicCompletion(
  db: Pool | PoolClient,
  orchestrator: OrchestratorService,
  payload: RunRequest,
  options?: {
    signal?: AbortSignal;
    onEvent?: (event: RunEvent) => void;
    logger?: any;
    waitForToolApproval?: any;
    toolLoopTimeoutMs?: number;
    toolCallLimit?: import('./run-limits.js').ToolCallLimit;
    toolResultMaxChars?: number;
    userId?: string;
    role?: string;
  }
): Promise<RunEvent[]> {
  const events: RunEvent[] = [];
  const emit = (event: RunEvent) => {
    events.push(event);
    options?.onEvent?.(event);
  };

  const { provider, model, apiKey, warnings } = await loadProviderModel(db, payload.provider_id, payload.model_id);
  for (const warning of warnings) {
    emit({ type: 'warning', message: warning });
  }

  // Extended thinking: the model's reasoning_effort metadata (same field the
  // OpenAI paths use) maps 1:1 onto Anthropic's output_config.effort levels.
  // Current models (4.6+) use adaptive thinking; the legacy budget_tokens
  // mechanism is rejected with 400 on 4.7+ and is not supported here.
  // display: "summarized" is required for readable thinking text — the default
  // on 4.7+/Sonnet 5 is "omitted" (empty text, billed the same).
  const reasoningEffort = extractMetadataString(
    (model.metadata ?? {}) as Record<string, unknown>,
    ['reasoning_effort', 'reasoningEffort']
  );
  const thinkingEnabled = !!reasoningEffort && reasoningEffort !== 'none';

  if (!apiKey) {
    throw new Error(`API key for provider ${payload.provider_id} could not be resolved.`);
  }

  const client = new Anthropic({
    apiKey,
    baseURL: provider.baseUrl || undefined
  });

  const startedAt = Date.now();
  const toolLoopTimeoutMs = options?.toolLoopTimeoutMs ?? DEFAULT_TOOL_LOOP_TIMEOUT_MS;
  const timeoutAt = startedAt + toolLoopTimeoutMs;

  const conversation: ChatMessage[] = [...payload.messages];
  const toolset = Array.isArray(payload.toolset) ? payload.toolset : [];

  const metadataApproval = typeof payload.options === 'object' && payload.options !== null
    ? (payload.options as any).metadata
    : undefined;
  const toolApprovalMode: ToolApprovalMode = payload.tool_approval ||
    (metadataApproval?.tool_approval === 'granted' || metadataApproval?.tool_approval === 'denied'
      ? metadataApproval.tool_approval : 'prompt');

  let toolPermissions: Record<string, 'once' | 'always'> = {};
  if (payload.tool_permissions && typeof payload.tool_permissions === 'object') {
    toolPermissions = { ...(payload.tool_permissions as Record<string, 'once' | 'always'>) };
  } else if (metadataApproval?.tool_permissions && typeof metadataApproval.tool_permissions === 'object') {
    toolPermissions = { ...metadataApproval.tool_permissions };
  }

  let toolCallCounter = 0;
  // A tool result goes to the model cut to this bound, see capToolText.
  const maxResultChars = options?.toolResultMaxChars ?? DEFAULT_TOOL_RESULT_MAX_CHARS;
  const capped = (text: string, def: { server?: string; name: string }): string => {
    const cut = capToolText(text, maxResultChars);
    if (!cut) return text;
    emit(toolResultTruncatedWarning(def.server, def.name, cut.originalLength, maxResultChars));
    return cut.text;
  };
  let wrapUp: LimitReason | null = null;
  let wrapUpSent = false;

  // Resolve the prompt-caching toggle once per run (Anthropic-only lever).
  const cachingEnabled = await isPromptCachingEnabled(db);
  // Response streaming (global 'response_streaming' toggle): emit run_token
  // deltas while the model generates instead of one block at the end.
  const streamingEnabled = await getSystemFlag(db, 'response_streaming');
  // Cap on tool calls per run: the agent's own or the global setting, resolved
  // in runProviderCompletion.
  const maxToolCalls = options?.toolCallLimit?.limit ?? await getSystemNumber(db, 'max_tool_calls', DEFAULT_MAX_TOOL_CALLS);

  while (true) {
    if (options?.signal?.aborted) {
      emit({ type: 'error', code: 'aborted', message: 'Run was aborted by user.' });
      break;
    }

    if (!wrapUp && isPastDeadline(timeoutAt, startedAt, options?.waitForToolApproval)) {
      wrapUp = 'time';
    }
    // A limit is reached: one more request, without tools, for a closing
    // answer — see run-limits.ts. A second pass here means that request did
    // not end the run, so it stops the hard way.
    if (wrapUp) {
      if (wrapUpSent) {
        emit(limitError(wrapUp));
        break;
      }
      wrapUpSent = true;
      emit(limitWarning(wrapUp, options?.toolCallLimit));
      conversation.push({
        role: 'user',
        content: wrapUpNotice(wrapUp, { maxToolCalls, timeoutSeconds: Math.round(toolLoopTimeoutMs / 1000) })
      });
    }

    const { system, messages } = mapMessagesForAnthropic(conversation);
    const anthropicTools = mapToolsForAnthropic(toolset);

    // Prompt caching (Anthropic only caches with explicit cache_control), gated
    // by the global 'anthropic_prompt_caching' toggle:
    //  1. system block — caches tools + system together (render order is
    //     tools → system → messages), the large stable prefix.
    //  2. last message — caches the growing conversation incrementally; on the
    //     next request this breakpoint becomes a cache read. Date/time is in the
    //     non-cacheable suffix (appendDateTimeContext), so the prefix stays stable.
    // When disabled, system is sent as a plain string (no cache_control) so no
    // cache_creation write premium is incurred.
    const systemBlocks = system
      ? cachingEnabled
        ? [{ type: 'text' as const, text: system, cache_control: { type: 'ephemeral' as const } }]
        : system
      : undefined;
    if (cachingEnabled) {
      markLastMessageForCaching(messages);
    }

    emit({ type: 'step_start', step: 'dispatch_provider_request', timestamp: new Date().toISOString() });

    try {
      const requestParams = {
        model: payload.model_id,
        max_tokens: (payload.options?.max_tokens as number) ?? 8192,
        system: systemBlocks as any,
        messages: messages as any,
        tools: anthropicTools.length > 0 ? anthropicTools : undefined,
        // The tools stay in the request (the history refers to them and the
        // cached prefix stays intact); the model is only barred from calling.
        ...(wrapUpSent && anthropicTools.length > 0 ? { tool_choice: { type: 'none' } } : {}),
        // Sampling params are rejected alongside thinking (and removed
        // entirely on Opus 4.7+), so they are only sent with thinking off.
        temperature: thinkingEnabled ? undefined : ((payload.options?.temperature as number) ?? undefined),
        top_p: thinkingEnabled ? undefined : ((payload.options?.top_p as number) ?? undefined),
        ...(thinkingEnabled
          ? {
              thinking: { type: 'adaptive', display: 'summarized' },
              output_config: { effort: reasoningEffort }
            }
          : {})
      } as any;

      let response: Anthropic.Message;
      if (streamingEnabled) {
        // SDK stream helper: emits text deltas as they arrive; finalMessage()
        // resolves to the same Message shape as the non-streaming call, so the
        // tool-loop below is identical for both paths.
        const stream = client.messages.stream(requestParams, { signal: options?.signal });
        stream.on('text', (delta: string) => {
          if (delta) emit({ type: 'run_token', role: 'assistant', text: delta });
        });
        response = await stream.finalMessage();
      } else {
        response = await client.messages.create({ ...requestParams, stream: false }, {
          signal: options?.signal
        });
      }

      emit({
        type: 'tokens',
        prompt: response.usage.input_tokens,
        completion: response.usage.output_tokens,
        cacheRead: (response.usage as any).cache_read_input_tokens ?? 0,
        cacheCreation: (response.usage as any).cache_creation_input_tokens ?? 0
      });

      if (response.stop_reason === 'max_tokens') {
        emit({
          type: 'warning',
          message: 'Response truncated at max_tokens — tool call arguments may be incomplete.'
        });
      }

      let assistantText = '';
      const toolCalls: any[] = [];
      // thinking / redacted_thinking blocks — kept verbatim (incl. signature)
      // for replay in follow-up requests within this tool loop.
      const reasoningBlocks: any[] = [];
      let reasoningText = '';

      for (const content of response.content) {
        if (content.type === 'text') {
          assistantText += content.text;
        } else if (content.type === 'tool_use') {
          toolCalls.push(content);
        } else if ((content as any).type === 'thinking') {
          reasoningBlocks.push(content);
          reasoningText += (content as any).thinking ?? '';
        } else if ((content as any).type === 'redacted_thinking') {
          reasoningBlocks.push(content);
        }
      }

      if (reasoningBlocks.length > 0) {
        emit({
          type: 'reasoning',
          text: reasoningText,
          redacted: reasoningBlocks.some((b) => b.type === 'redacted_thinking') || undefined,
          timestamp: new Date().toISOString()
        });
      }

      if (wrapUpSent && wrapUp) {
        // The closing answer. Tool calls in it are ignored — none were offered.
        if (assistantText.trim()) {
          emit({ type: 'complete', status: 'success', output: assistantText });
        } else {
          emit(limitError(wrapUp));
        }
        break;
      }

      // Add assistant response to conversation
      const assistantMessage: ChatMessage = {
        role: 'assistant',
        content: assistantText,
        tool_calls: toolCalls.map(tc => ({
          id: tc.id,
          type: 'function',
          function: {
            name: tc.name,
            arguments: JSON.stringify(tc.input)
          }
        })),
        ...(reasoningBlocks.length > 0 ? { reasoning_blocks: reasoningBlocks } : {})
      };
      conversation.push(assistantMessage);

      if (toolCalls.length === 0) {
        // Final response
        emit({ type: 'complete', status: 'success', output: assistantText });
        break;
      }

      // Handle Tool Calls
      for (const tc of toolCalls) {
        if (options?.signal?.aborted) {
          emit({ type: 'error', code: 'aborted', message: 'Run was aborted by user.' });
          return events;
        }

        toolCallCounter++;
        if (toolCallCounter > maxToolCalls) {
          // Every tool_use needs a result, so this call and the ones after it
          // are answered as not executed before the closing request goes out.
          for (const skipped of toolCalls.slice(toolCalls.indexOf(tc))) {
            const skippedDef = toolset.find((t) => (t.call_name || t.name) === skipped.name);
            emit({
              type: 'tool_call',
              call_id: skipped.id,
              tool: skippedDef?.name ?? skipped.name,
              server: skippedDef?.server ?? '',
              status: 'error',
              arguments: skipped.input,
              error: skippedCallText('tool_calls'),
              finished_at: new Date().toISOString()
            });
            conversation.push({ role: 'tool', content: `Error: ${skippedCallText('tool_calls')}`, tool_call_id: skipped.id });
          }
          wrapUp = 'tool_calls';
          break;
        }

        const toolDef = toolset.find(t => (t.call_name || t.name) === tc.name);
        if (!toolDef) {
          emit({ 
            type: 'error', 
            code: 'tool_not_found', 
            message: `Tool "${tc.name}" not found.`,
            metadata: { 
              tool: tc.name,
              available: toolset.map(t => t.call_name || t.name).join(', ')
            }
          });
          return events;
        }

        const toolKey = `${toolDef.server}::${toolDef.name}`;
        const permission = toolPermissions[toolKey];
        const isAlwaysAllowed = toolApprovalMode === 'granted' || permission === 'always';
        const needsApproval = !isAlwaysAllowed && typeof options?.waitForToolApproval === 'function';

        let finalMode: 'once' | 'always' | 'deny' = isAlwaysAllowed ? 'always' : 'deny';

        if (needsApproval) {
          emit({
            type: 'tool_call',
            call_id: tc.id,
            tool: toolDef.name,
            server: toolDef.server,
            status: 'requested',
            arguments: tc.input,
            started_at: new Date().toISOString()
          });

          try {
            finalMode = await options!.waitForToolApproval!(tc.id, {
              server: toolDef.server,
              tool: toolDef.name,
              arguments: tc.input
            });
          } catch {
            finalMode = 'deny';
          }

          if (finalMode === 'always') {
            toolPermissions[toolKey] = 'always';
          }
        }

        if (finalMode === 'deny') {
          const errorMsg = 'Tool call rejected by user.';
          emit({
            type: 'tool_call',
            call_id: tc.id,
            tool: toolDef.name,
            server: toolDef.server,
            status: 'error',
            error: errorMsg,
            arguments: tc.input,
            finished_at: new Date().toISOString()
          });
          conversation.push({
            role: 'tool',
            content: `Error: ${errorMsg}`,
            tool_call_id: tc.id
          });
          continue;
        }

        try {
          const result = await orchestrator.callTool(toolDef.server, {
            name: toolDef.name,
            arguments: tc.input
          }, {
            run: {
              agent_id: payload.agent_id,
              task_id: payload.task_id,
              options: payload.options,
            },
            db,
            userId: options?.userId,
            role: options?.role,
            onEvent: emit,
            waitForToolApproval: options?.waitForToolApproval
          });

          // A tool that ran and failed is an error, not a success with an
          // error text in it — see mcpErrorText.
          const reported = mcpErrorText(result);
          if (reported !== null) {
            emit({
              type: 'tool_call',
              call_id: tc.id,
              tool: toolDef.name,
              server: toolDef.server,
              status: 'error',
              arguments: tc.input,
              error: reported,
              finished_at: new Date().toISOString()
            });
            conversation.push({ role: 'tool', content: `Error: ${capped(reported, toolDef)}`, tool_call_id: tc.id });
            continue;
          }

          emit({
            type: 'tool_call',
            call_id: tc.id,
            tool: toolDef.name,
            server: toolDef.server,
            status: 'success',
            arguments: tc.input,
            result,
            finished_at: new Date().toISOString()
          });

          conversation.push({
            role: 'tool',
            content: capped(typeof result === 'string' ? result : JSON.stringify(result), toolDef),
            tool_call_id: tc.id
          });

        } catch (toolError) {
          const errorMsg = toolError instanceof Error ? toolError.message : String(toolError);
          emit({
            type: 'tool_call',
            call_id: tc.id,
            tool: toolDef.name,
            server: toolDef.server,
            status: 'error',
            error: errorMsg,
            finished_at: new Date().toISOString()
          });
          conversation.push({
            role: 'tool',
            content: `Error: ${capped(errorMsg, toolDef)}`,
            tool_call_id: tc.id
          });
        }
      }

      // Continue loop to send tool results back to Claude
      continue;

    } catch (error) {
      if ((error as any).name === 'AbortError' || options?.signal?.aborted) {
        emit({ type: 'error', code: 'aborted', message: 'Run was aborted by user.' });
        break;
      }
      const message = error instanceof Error ? error.message : 'Error communicating with Anthropic.';
      emit({ type: 'error', code: 'provider_request_failed', message });
      break;
    }
  }

  return events;
}

/**
 * Converts MCP tool result content into proper Anthropic content blocks.
 * MCP tools may return [{type:"text",text:"..."}, {type:"image",data:"...",mimeType:"..."}].
 * The host JSON.stringify's the result before storing, so we need to parse it back
 * and convert to Anthropic content blocks so images are passed as vision inputs.
 */
function parseMcpToolResultContent(raw: string | { text: string }[] | undefined): string | Anthropic.ToolResultBlockParam['content'] {
  if (Array.isArray(raw)) raw = raw.map(c => c.text).join('\n');
  if (!raw) return '';
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return raw;
  }
  // Shape: { content: [...] } (raw MCP call result) or [...] directly
  const items: unknown[] = Array.isArray(parsed)
    ? parsed
    : Array.isArray((parsed as any)?.content)
      ? (parsed as any).content
      : null;
  if (!items) return raw;

  const blocks: Anthropic.ToolResultBlockParam['content'] = [];
  for (const item of items) {
    if (!item || typeof item !== 'object') continue;
    const it = item as Record<string, unknown>;
    if (it.type === 'image' && typeof it.data === 'string' && typeof it.mimeType === 'string') {
      // MCP ImageContent → Anthropic image block
      blocks.push({
        type: 'image',
        source: { type: 'base64', media_type: it.mimeType as any, data: it.data }
      });
    } else if (it.type === 'text' && typeof it.text === 'string') {
      // Check if the text contains an embedded data-URI image (generated by execute_python/generate_chart)
      const DATA_IMG_RE = /!\[[^\]]*\]\((data:image\/([^;]+);base64,([A-Za-z0-9+/=]+))\)/g;
      let lastIndex = 0;
      let match: RegExpExecArray | null;
      const textBlocks: string[] = [];
      while ((match = DATA_IMG_RE.exec(it.text)) !== null) {
        const before = it.text.slice(lastIndex, match.index).trim();
        if (before) textBlocks.push(before);
        // Flush accumulated text before image
        if (textBlocks.length) {
          blocks.push({ type: 'text', text: textBlocks.join('\n') });
          textBlocks.length = 0;
        }
        blocks.push({
          type: 'image',
          source: { type: 'base64', media_type: `image/${match[2]}` as any, data: match[3] }
        });
        lastIndex = match.index + match[0].length;
      }
      const remainder = it.text.slice(lastIndex).trim();
      if (remainder) blocks.push({ type: 'text', text: remainder });
    }
  }
  return blocks.length > 0 ? blocks : raw;
}

type AnthropicContentBlock = Record<string, any>;

interface MappedMessage {
  role: 'user' | 'assistant';
  content: AnthropicContentBlock[];
}

/** Plain text view of a ChatMessage content field (string or text parts). */
function contentToText(content: ChatMessage['content']): string {
  return typeof content === 'string' ? content : content.map((c) => c.text).join(' ');
}

function isThinkingBlock(block: AnthropicContentBlock | undefined): boolean {
  return !!block && (block.type === 'thinking' || block.type === 'redacted_thinking');
}

/**
 * Replays a user turn in the order the API requires: every tool_result block
 * first, then the remaining blocks. Tool results must open the user message
 * that follows an assistant tool_use turn — merging a later user turn (e.g. the
 * wrap-up notice after skipped calls) must not push text in front of them.
 */
function orderUserBlocks(blocks: AnthropicContentBlock[]): AnthropicContentBlock[] {
  const toolResults = blocks.filter((b) => b.type === 'tool_result');
  const rest = blocks.filter((b) => b.type !== 'tool_result');
  return [...toolResults, ...rest];
}

/**
 * Replays an assistant turn as thinking/redacted_thinking → text → tool_use.
 * Thinking blocks keep their exact object (signature included) and must
 * precede everything else. Merging adjacent assistant messages must not bury
 * them behind another message's text or separate them from their tool calls,
 * so the merged blocks are regrouped into this order.
 */
function orderAssistantBlocks(blocks: AnthropicContentBlock[]): AnthropicContentBlock[] {
  const thinking = blocks.filter(isThinkingBlock);
  const texts = blocks.filter((b) => b.type === 'text');
  const toolUses = blocks.filter((b) => b.type === 'tool_use');
  const rest = blocks.filter((b) => !isThinkingBlock(b) && b.type !== 'text' && b.type !== 'tool_use');
  return [...thinking, ...texts, ...toolUses, ...rest];
}

/**
 * Enforces the API's history shape until stable:
 * 1. no empty turns,
 * 2. alternating user/assistant turns (adjacent same-role turns merged, keeping
 *    thinking blocks in front and tool results first),
 * 3. every tool_use answered by a tool_result (see fixToolPairing).
 * One pass can feed the next: dropping an orphan result may empty a turn, and
 * merging that turn away may put two assistant turns side by side. Iterate
 * until a pass changes nothing (bounded, since each pass only shortens the
 * list or fills missing results once).
 */
function normalizeMessages(messages: MappedMessage[]): void {
  for (let pass = 0; pass < 5; pass++) {
    let changed = false;

    // 1. Drop empty turns (the API rejects empty content).
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].content.length === 0) {
        messages.splice(i, 1);
        changed = true;
      }
    }

    // 2. Merge adjacent same-role turns, regrouping their blocks.
    const merged: MappedMessage[] = [];
    for (const m of messages) {
      const last = merged[merged.length - 1];
      if (last && last.role === m.role) {
        const blocks = [...last.content, ...m.content];
        last.content = m.role === 'assistant'
          ? orderAssistantBlocks(blocks)
          : orderUserBlocks(blocks);
        changed = true;
      } else {
        merged.push({
          role: m.role,
          content: m.role === 'assistant'
            ? orderAssistantBlocks(m.content)
            : orderUserBlocks(m.content)
        });
      }
    }
    messages.splice(0, messages.length, ...merged);

    // 3. Pair tool_use with tool_result.
    if (fixToolPairing(messages)) changed = true;

    if (!changed) break;
  }
}

/**
 * Keeps tool_use and tool_result paired after the merge pass. Every tool_use
 * needs a tool_result in the user message that immediately follows its assistant
 * message; a result whose tool_use is not in that message is dropped (the API
 * rejects both shapes). A call without a recorded result — e.g. a run that
 * exited before the result was pushed — gets an error result so the turn stays
 * replayable. Returns true when the history was changed.
 */
function fixToolPairing(messages: MappedMessage[]): boolean {
  let changed = false;
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i];

    if (message.role === 'user') {
      const previous = messages[i - 1];
      const answeredToolUses = new Set(
        previous && previous.role === 'assistant'
          ? previous.content.filter((b) => b.type === 'tool_use').map((b) => b.id)
          : []
      );
      const kept = message.content.filter(
        (b) => b.type !== 'tool_result' || answeredToolUses.has(b.tool_use_id)
      );
      if (kept.length !== message.content.length) {
        message.content = kept;
        changed = true;
      }
      continue;
    }

    const toolUseIds = message.content
      .filter((b) => b.type === 'tool_use')
      .map((b) => b.id);
    if (toolUseIds.length === 0) continue;

    let next = messages[i + 1];
    if (!next || next.role !== 'user') {
      next = { role: 'user', content: [] };
      messages.splice(i + 1, 0, next);
      changed = true;
    }
    const answeredIds = new Set(
      next.content.filter((b) => b.type === 'tool_result').map((b) => b.tool_use_id)
    );
    const missing = toolUseIds.filter((id) => !answeredIds.has(id));
    if (missing.length > 0) {
      next.content = [
        ...missing.map((id) => ({
          type: 'tool_result',
          tool_use_id: id,
          content: 'Error: No result was recorded for this tool call.',
          is_error: true
        })),
        ...next.content
      ];
      changed = true;
    }
  }
  return changed;
}

export function mapMessagesForAnthropic(messages: ChatMessage[]) {
  let system = '';
  const anthropicMessages: MappedMessage[] = [];

  for (const msg of messages) {
    if (msg.role === 'system') {
      system += (system ? '\n' : '') + contentToText(msg.content);
      continue;
    }

    if (msg.role === 'tool') {
      // Anthropic tool results live in a 'user' message as tool_result blocks.
      // Append to the trailing user turn (created if needed); the final ordering
      // pass puts every tool_result in front of any text in that message.
      let lastMsg = anthropicMessages[anthropicMessages.length - 1];
      if (!lastMsg || lastMsg.role !== 'user') {
        lastMsg = { role: 'user', content: [] };
        anthropicMessages.push(lastMsg);
      }
      lastMsg.content.push({
        type: 'tool_result',
        tool_use_id: msg.tool_call_id,
        content: parseMcpToolResultContent(msg.content)
      });
      continue;
    }

    if (msg.role === 'assistant') {
      const content: AnthropicContentBlock[] = [];
      // Thinking blocks must be replayed verbatim (token-for-token, signature
      // included) and first — the API validates their position and signature.
      if (Array.isArray(msg.reasoning_blocks)) {
        content.push(...msg.reasoning_blocks as AnthropicContentBlock[]);
      }
      const text = contentToText(msg.content);
      if (text) {
        content.push({ type: 'text', text });
      }
      if (msg.tool_calls) {
        for (const tc of msg.tool_calls) {
          content.push({
            type: 'tool_use',
            id: tc.id,
            name: tc.function.name,
            input: JSON.parse(tc.function.arguments)
          });
        }
      }
      if (content.length > 0) {
        anthropicMessages.push({ role: 'assistant', content });
      }
      continue;
    }

    if (msg.role === 'user') {
      const text = contentToText(msg.content);
      if (text) {
        anthropicMessages.push({ role: 'user', content: [{ type: 'text', text }] });
      }
    }
  }

  // Claude requirements: alternating user/assistant turns, every tool_use
  // answered by a tool_result, no empty content — see normalizeMessages.
  normalizeMessages(anthropicMessages);

  return { system, messages: anthropicMessages };
}

/**
 * Adds a cache_control breakpoint to the last content block of the last message,
 * so the conversation history up to this point is cached and read back on the
 * next request (incremental prompt caching). String content is promoted to a
 * single text block to carry the marker.
 *
 * Thinking and redacted_thinking blocks are never touched: the API requires
 * them replayed exactly as received, signature included, and a cache marker on
 * one would rewrite it. If such a block were last, the marker moves back to
 * the last ordinary block of that same message.
 */
export function markLastMessageForCaching(messages: any[]): void {
  if (!Array.isArray(messages) || messages.length === 0) return;
  const last = messages[messages.length - 1];
  if (typeof last.content === 'string') {
    last.content = [{ type: 'text', text: last.content, cache_control: { type: 'ephemeral' } }];
    return;
  }
  if (!Array.isArray(last.content) || last.content.length === 0) return;
  for (let i = last.content.length - 1; i >= 0; i--) {
    const block = last.content[i];
    if (!block || typeof block !== 'object' || isThinkingBlock(block)) continue;
    last.content[i] = { ...block, cache_control: { type: 'ephemeral' } };
    return;
  }
}

// Global toggle for Anthropic prompt caching (system_settings key
// 'anthropic_prompt_caching'). Anthropic is the only path where caching can cost
// more than it saves: cache_creation is billed ~1.25× and, if the prefix is not
// re-read within the 5-min TTL (e.g. sporadic single-shot runs), the write
// premium outweighs the read savings.
async function isPromptCachingEnabled(db: Pool | PoolClient): Promise<boolean> {
  return getSystemFlag(db, 'anthropic_prompt_caching');
}

function mapToolsForAnthropic(tools: RunToolDefinition[]): Anthropic.Tool[] {
  return tools.map(t => ({
    name: t.call_name || t.name,
    description: t.description || '',
    input_schema: (t.parameters as any) || { type: 'object', properties: {} }
  }));
}
