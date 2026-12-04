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
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mapMessagesForAnthropic, markLastMessageForCaching } from './anthropic-runner.js';
import type { ChatMessage } from './types.js';

type Block = Record<string, any>;
type MappedMessage = { role: 'user' | 'assistant'; content: Block[] };

/**
 * Asserts the invariants the API checks on every request:
 * - every assistant turn replays thinking/redacted_thinking → text → tool_use,
 *   with thinking objects untouched;
 * - every tool_use is answered by exactly one tool_result in the user turn
 *   that directly follows, and every user tool_result refers to a tool_use in
 *   the preceding assistant turn;
 * - tool_results come before text inside a user turn.
 */
function assertReplayable(messages: MappedMessage[], originalThinking: Block[] = []): void {
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i];
    if (message.role === 'assistant') {
      const thinking = message.content.filter(isThinkingBlock);
      assert.ok(
        message.content.every((b, index) => !isThinkingBlock(b) || index < thinking.length),
        'thinking blocks are first'
      );
      const textIndex = message.content.findIndex((b) => b.type === 'text');
      const toolUseIndex = message.content.findIndex((b) => b.type === 'tool_use');
      if (textIndex >= 0 && toolUseIndex >= 0) {
        assert.ok(textIndex < toolUseIndex, 'text precedes tool_use');
      }
      for (const block of thinking) {
        // Verbatim replay: signature (thinking) / data (redacted) unchanged.
        const original = originalThinking.find((o) =>
          o.type === block.type &&
          (block.type === 'thinking'
            ? o.signature === block.signature
            : o.data === block.data)
        );
        if (original) assert.deepEqual(block, original);
      }
      const toolUses = message.content.filter((b) => b.type === 'tool_use').map((b) => b.id);
      if (toolUses.length > 0) {
        const next = messages[i + 1];
        assert.ok(next && next.role === 'user', `turn ${i}: tool_use must be followed by a user turn`);
        const results = next.content.filter((b) => b.type === 'tool_result').map((b) => b.tool_use_id);
        for (const id of toolUses) {
          assert.equal(results.filter((r) => r === id).length, 1, `turn ${i}: tool_use ${id} answered exactly once`);
        }
        assert.equal(results.length, toolUses.length, `turn ${i}: no tool_result without a tool_use`);
      }
    } else {
      const toolResultIndex = message.content.findIndex((b) => b.type === 'tool_result');
      const firstTextIndex = message.content.findIndex((b) => b.type === 'text');
      if (toolResultIndex >= 0 && firstTextIndex >= 0) {
        assert.ok(toolResultIndex < firstTextIndex, 'tool_results precede text in a user turn');
      }
      const previous = messages[i - 1];
      const toolUses = previous && previous.role === 'assistant'
        ? previous.content.filter((b) => b.type === 'tool_use').map((b) => b.id)
        : [];
      for (const block of message.content.filter((b) => b.type === 'tool_result')) {
        assert.ok(toolUses.includes(block.tool_use_id), 'tool_result refers to the preceding tool_use');
      }
    }
  }
}

function isThinkingBlock(block: Block): boolean {
  return block.type === 'thinking' || block.type === 'redacted_thinking';
}

const thinkingBlock = (id: string, signature = `sig-${id}`): Block => ({
  type: 'thinking',
  thinking: `reasoning ${id}`,
  signature
});

function toolCall(id: string, name = 'get_weather', args = '{"city":"Berlin"}') {
  return { id, type: 'function' as const, function: { name, arguments: args } };
}

test('mapMessagesForAnthropic: thinking blocks are replayed verbatim and first in content', () => {
  const thinkingBlock = { type: 'thinking', thinking: 'step 1: check the weather', signature: 'sig-abc' };
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'What is the weather?' },
    {
      role: 'assistant',
      content: 'Let me check.',
      tool_calls: [
        { id: 'toolu_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Berlin"}' } }
      ],
      reasoning_blocks: [thinkingBlock]
    },
    { role: 'tool', content: 'Sunny, 22°C', tool_call_id: 'toolu_1' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  const assistant = messages.find((m: any) => m.role === 'assistant');
  assert.ok(assistant, 'assistant message present');
  assert.ok(Array.isArray(assistant.content));
  // Order required by the API: thinking → text → tool_use
  assert.equal(assistant.content[0].type, 'thinking');
  assert.deepEqual(assistant.content[0], thinkingBlock);
  assert.equal(assistant.content[1].type, 'text');
  assert.equal(assistant.content[2].type, 'tool_use');
});

test('mapMessagesForAnthropic: redacted_thinking blocks pass through unchanged', () => {
  const redacted = { type: 'redacted_thinking', data: 'opaque-blob' };
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Hi' },
    { role: 'assistant', content: 'Hello!', reasoning_blocks: [redacted] },
    { role: 'user', content: 'Continue' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  const assistant = messages.find((m: any) => m.role === 'assistant');
  assert.ok(assistant);
  assert.deepEqual(assistant.content[0], redacted);
});

test('mapMessagesForAnthropic: assistant without reasoning blocks is unchanged', () => {
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Hi' },
    { role: 'assistant', content: 'Hello!' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  const assistant = messages.find((m: any) => m.role === 'assistant');
  assert.ok(assistant);
  assert.equal(assistant.content.length, 1);
  assert.equal(assistant.content[0].type, 'text');
});

test('mapMessagesForAnthropic: multi-round tool loop keeps thinking → text → tool_use per turn', () => {
  const t1 = thinkingBlock('round1');
  const t2 = thinkingBlock('round2');
  const conversation: ChatMessage[] = [
    { role: 'system', content: 'You are a weather agent.' },
    { role: 'user', content: 'Weather in Berlin and Hamburg?' },
    {
      role: 'assistant',
      content: 'Checking both cities.',
      tool_calls: [
        toolCall('toolu_1', 'get_weather', '{"city":"Berlin"}'),
        toolCall('toolu_2', 'get_weather', '{"city":"Hamburg"}')
      ],
      reasoning_blocks: [t1]
    },
    { role: 'tool', content: 'Berlin: sunny, 22°C', tool_call_id: 'toolu_1' },
    { role: 'tool', content: 'Hamburg: rain, 16°C', tool_call_id: 'toolu_2' },
    {
      role: 'assistant',
      content: 'Berlin is sunny; Hamburg is rainy.',
      tool_calls: [toolCall('toolu_3', 'get_forecast', '{"city":"Berlin"}')],
      reasoning_blocks: [t2]
    },
    { role: 'tool', content: 'Forecast: dry for three days', tool_call_id: 'toolu_3' },
    { role: 'assistant', content: 'All done.' }
  ];

  const { system, messages } = mapMessagesForAnthropic(conversation);
  assert.equal(system, 'You are a weather agent.');
  const assistants = messages.filter((m: MappedMessage) => m.role === 'assistant');
  assert.equal(assistants.length, 3);

  // Round 1: thinking, text, then both tool calls in request order.
  assert.deepEqual(assistants[0].content, [
    t1,
    { type: 'text', text: 'Checking both cities.' },
    { type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: { city: 'Berlin' } },
    { type: 'tool_use', id: 'toolu_2', name: 'get_weather', input: { city: 'Hamburg' } }
  ]);
  // Round 2: thinking first again, then text, then the follow-up call.
  assert.equal(assistants[1].content[0].type, 'thinking');
  assert.deepEqual(assistants[1].content[0], t2);
  assert.equal(assistants[1].content[1].type, 'text');
  assert.equal(assistants[1].content[2].type, 'tool_use');
  assert.deepEqual(assistants[1].content[2], {
    type: 'tool_use', id: 'toolu_3', name: 'get_forecast', input: { city: 'Berlin' }
  });
  // Final assistant turn has no thinking and only text.
  assert.equal(assistants[2].content.length, 1);
  assert.equal(assistants[2].content[0].type, 'text');

  // Both tool results of round 1 share the user turn directly after it.
  const userAfterRound1 = messages.findIndex((m: MappedMessage) => m.role === 'user' && m.content.some((b) => b.type === 'tool_result')) as number;
  assert.ok(userAfterRound1 > 0);
  assert.equal(messages[userAfterRound1].role, 'user');
  const resultIds = messages[userAfterRound1].content.map((b) => b.tool_use_id);
  assert.deepEqual(resultIds, ['toolu_1', 'toolu_2']);
  assert.equal(messages[userAfterRound1 - 1].role, 'assistant');

  assertReplayable(messages, [t1, t2]);
});

test('mapMessagesForAnthropic: merged assistant turns keep thinking blocks first', () => {
  // Two assistant records for one turn (e.g. a text-only fragment recorded
  // ahead of the reasoning-bearing turn). The merge must not bury thinking
  // behind the earlier text, and pairing must still line up.
  const t1 = thinkingBlock('merge');
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Go' },
    { role: 'assistant', content: 'First part.' },
    { role: 'assistant', content: 'Second part.', tool_calls: [toolCall('toolu_m')], reasoning_blocks: [t1] },
    { role: 'tool', content: 'ok', tool_call_id: 'toolu_m' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  // The two assistant records merge into one; so must the tool result turn.
  assert.equal(messages.length, 3);
  const assistant = messages[1];
  assert.equal(assistant.role, 'assistant');
  assert.deepEqual(assistant.content[0], t1);
  const types = assistant.content.map((b) => b.type);
  assert.deepEqual(types, ['thinking', 'text', 'text', 'tool_use']);
  const texts = assistant.content.filter((b) => b.type === 'text').map((b) => b.text);
  assert.deepEqual(texts, ['First part.', 'Second part.']);

  assertReplayable(messages, [t1]);
});

test('mapMessagesForAnthropic: denied tool call stays paired into the next round', () => {
  const t1 = thinkingBlock('deny');
  const t2 = thinkingBlock('deny-next');
  // Deny path pushes "Error: Tool call rejected by user." as the tool result;
  // the following model turn then answers without tools.
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Delete the log files.' },
    {
      role: 'assistant',
      content: 'I would delete them.',
      tool_calls: [toolCall('toolu_denied', 'delete_files', '{"path":"/tmp/x.log"}')],
      reasoning_blocks: [t1]
    },
    { role: 'tool', content: 'Error: Tool call rejected by user.', tool_call_id: 'toolu_denied' },
    { role: 'assistant', content: 'Understood, I will not delete anything.', reasoning_blocks: [t2] }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  assertReplayable(messages, [t1, t2]);
  assert.equal(messages.length, 4);
  assert.deepEqual(messages[1].content, [
    t1,
    { type: 'text', text: 'I would delete them.' },
    { type: 'tool_use', id: 'toolu_denied', name: 'delete_files', input: { path: '/tmp/x.log' } }
  ]);
  assert.equal(messages[2].role, 'user');
  assert.equal(messages[2].content.length, 1);
  assert.equal(messages[2].content[0].type, 'tool_result');
  assert.equal(messages[2].content[0].tool_use_id, 'toolu_denied');
  assert.equal(messages[2].content[0].content, 'Error: Tool call rejected by user.');
  // The next round leads with its own thinking block, still verbatim.
  assert.deepEqual(messages[3].content[0], t2);
});

test('mapMessagesForAnthropic: tool error and skipped-limit results stay paired', () => {
  const t1 = thinkingBlock('error');
  const t2 = thinkingBlock('skipped');
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Run the job.' },
    {
      role: 'assistant',
      content: '',
      tool_calls: [toolCall('toolu_err', 'run_job', '{}')],
      reasoning_blocks: [t1]
    },
    // Tool ran and failed.
    { role: 'tool', content: 'Error: job crashed with exit code 1', tool_call_id: 'toolu_err' },
    // Next turn asks for more calls than the cap allows: the over-cap calls
    // are answered with skipped results before the wrap-up notice.
    {
      role: 'assistant',
      content: 'Trying more.',
      tool_calls: [
        toolCall('toolu_ok', 'run_job', '{"step":2}'),
        toolCall('toolu_skip', 'run_job', '{"step":3}')
      ],
      reasoning_blocks: [t2]
    },
    { role: 'tool', content: 'step 2 done', tool_call_id: 'toolu_ok' },
    { role: 'tool', content: 'Error: Not executed: the tool call limit of this run is reached.', tool_call_id: 'toolu_skip' },
    { role: 'user', content: '[System notice] Write your final answer now.' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  assertReplayable(messages, [t1, t2]);

  // The wrap-up notice merged into the result turn; results still lead.
  const last = messages[messages.length - 1];
  assert.equal(last.role, 'user');
  const types = last.content.map((b) => b.type);
  assert.deepEqual(types, ['tool_result', 'tool_result', 'text']);
  assert.deepEqual(
    last.content.filter((b) => b.type === 'tool_result').map((b) => b.tool_use_id),
    ['toolu_ok', 'toolu_skip']
  );
  // Skipped call keeps its error text untouched.
  const skipped = last.content.find((b) => b.type === 'tool_result' && b.tool_use_id === 'toolu_skip');
  assert.ok(skipped);
  assert.equal(skipped.content, 'Error: Not executed: the tool call limit of this run is reached.');
  // Thinking of the turn with the skipped call is still first.
  const assistantTurns = messages.filter((m) => m.role === 'assistant');
  assert.deepEqual(assistantTurns[1].content[0], t2);
});

test('mapMessagesForAnthropic: stray tool_result and empty turns are dropped', () => {
  // A missed/duplicated record can leave a result whose tool_use is not in the
  // preceding turn. The API rejects it, so it is dropped; empty turns are
  // dropped as well and the surrounding turns merge back into alternation.
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Search.' },
    // Stray result with no matching assistant tool_use.
    { role: 'tool', content: 'orphan output', tool_call_id: 'toolu_missing' },
    { role: 'assistant', content: '' }, // empty turn
    { role: 'user', content: 'Retry.' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  assertReplayable(messages);
  // 'Search.' and 'Retry.' merge; no tool_result survives.
  assert.equal(messages.length, 1);
  assert.equal(messages[0].role, 'user');
  assert.deepEqual(messages[0].content.map((b) => b.type), ['text', 'text']);
  assert.equal(messages[0].content.some((b) => b.type === 'tool_result'), false);
});

test('mapMessagesForAnthropic: an unanswered tool_use gets a synthetic result', () => {
  // A run that exits before recording the result must still replay as a valid
  // history on the next request rather than sending an orphaned tool_use.
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Check.' },
    { role: 'assistant', content: '', tool_calls: [toolCall('toolu_orphan')] },
    { role: 'user', content: 'Any news?' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  assertReplayable(messages);
  // The synthetic result is inserted in front of the later user text, which is
  // merged into the same turn — so the history still alternates.
  assert.equal(messages.length, 3);
  assert.equal(messages[1].role, 'assistant');
  assert.equal(messages[2].role, 'user');
  const orphanResult = messages[2].content.find((b) => b.type === 'tool_result');
  assert.ok(orphanResult);
  assert.equal(orphanResult.tool_use_id, 'toolu_orphan');
  assert.equal(orphanResult.is_error, true);
  const textBlock = messages[2].content.find((b) => b.type === 'text');
  assert.ok(textBlock);
  assert.equal(textBlock.text, 'Any news?');
});

test('markLastMessageForCaching: breakpoint sits on the last non-thinking block of the last message', () => {
  const t1 = thinkingBlock('cache');
  const conversation: ChatMessage[] = [
    { role: 'user', content: 'Weather?' },
    {
      role: 'assistant',
      content: 'Checking.',
      tool_calls: [toolCall('toolu_c')],
      reasoning_blocks: [t1]
    },
    { role: 'tool', content: 'Sunny, 22°C', tool_call_id: 'toolu_c' },
    { role: 'user', content: 'And tomorrow?' }
  ];

  const { messages } = mapMessagesForAnthropic(conversation);
  const assistantTurn = messages.findIndex((m: MappedMessage) => m.role === 'assistant') as number;
  const assistantBefore = JSON.stringify(messages[assistantTurn]);
  const lastTurnBefore = JSON.stringify(messages[messages.length - 1].content);

  markLastMessageForCaching(messages);

  // Only one breakpoint, on the very last block of the very last message.
  const marked = messages.flatMap((m: MappedMessage, mi: number) =>
    m.content
      .map((b, bi) => ({ mi, bi, block: b }))
      .filter((e) => e.block.cache_control)
  );
  assert.equal(marked.length, 1, 'exactly one cache breakpoint');
  assert.equal(marked[0].mi, messages.length - 1);
  assert.equal(marked[0].bi, messages[messages.length - 1].content.length - 1);
  assert.deepEqual(marked[0].block.cache_control, { type: 'ephemeral' });
  assert.equal(marked[0].block.type, 'text');

  // Thinking blocks are byte-for-byte what the API returned.
  const assistant = messages[assistantTurn];
  assert.deepEqual(assistant.content[0], t1);
  assert.equal(assistant.content[0].signature, 'sig-cache');
  assert.equal('cache_control' in assistant.content[0], false);
  assert.equal(JSON.stringify(assistant), assistantBefore, 'assistant turn is unchanged');

  // The last turn's text is unchanged apart from the breakpoint.
  const markedTurn = JSON.parse(JSON.stringify(messages[messages.length - 1].content));
  delete markedTurn[markedTurn.length - 1].cache_control;
  assert.equal(JSON.stringify(markedTurn), lastTurnBefore);
});

test('markLastMessageForCaching: a trailing thinking block is never marked', () => {
  // An assistant turn ending in thinking (no text/tool_use) is the last
  // message: the marker may not rewrite that block, so no breakpoint is set.
  const t1 = thinkingBlock('tail');
  const messages: MappedMessage[] = [
    { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
    { role: 'assistant', content: [t1] }
  ];

  const assistantBefore = JSON.stringify(messages[1].content);
  markLastMessageForCaching(messages);

  assert.deepEqual(messages[1].content[0], t1);
  assert.equal(JSON.stringify(messages[1].content), assistantBefore);
  // No breakpoint elsewhere either — the requirement is last message only.
  assert.equal(messages[0].content[0].cache_control, undefined);
});

