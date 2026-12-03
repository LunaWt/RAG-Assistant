import type { StoredMessage } from './api';
import type { Block, ChatEvent, ChatMessage, Hit, ToolResult } from './types';

function replacingLast(blocks: Block[], block: Block): Block[] {
  return [...blocks.slice(0, -1), block];
}

function parseToolResult(raw: unknown): ToolResult | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const obj = raw as Record<string, unknown>;
  const status = obj.status;
  const hits: Hit[] = Array.isArray(obj.hits) ? (obj.hits as Hit[]) : [];
  if (status === 'ok' || status === 'empty') return { status, hits };
  if (status === 'error') {
    return { status: 'error', hits, error: typeof obj.error === 'string' ? obj.error : 'Tool failed' };
  }
  return null;
}

function parseToolBlock(content: string): Block | null {
  try {
    const parsed = JSON.parse(content) as Record<string, unknown>;
    if (!Array.isArray(parsed.names) || !Array.isArray(parsed.args)) return null;
    const names = parsed.names.map((n) => String(n));
    const args = names.map((_, i) => {
      const a = (parsed.args as unknown[])[i];
      return typeof a === 'object' && a !== null ? (a as Record<string, unknown>) : {};
    });
    const rawResults = Array.isArray(parsed.results) ? parsed.results : [];
    const results = names.map((_, i) => parseToolResult(rawResults[i]));
    return { type: 'tool', names, args, results };
  } catch {
    return null;
  }
}

/** Converts persisted DB messages from GET /sessions/:id/messages into UI timeline messages. */
export function restoreMessages(stored: StoredMessage[]): ChatMessage[] {
  const restored: ChatMessage[] = [];
  for (const message of stored) {
    if (message.role === 'user') {
      const queries = message.blocks
        .filter((b) => b.type === 'user-query' && b.content)
        .map((b) => b.content);
      const fallback = queries.length > 0 ? queries : message.blocks.map((b) => b.content).filter(Boolean);
      restored.push({ role: 'user', content: fallback.join('\n') });
    } else if (message.role === 'assistant') {
      const blocks: Block[] = [];
      for (const b of message.blocks) {
        if (b.type === 'thought') blocks.push({ type: 'thought', text: b.content });
        else if (b.type === 'answer') blocks.push({ type: 'answer', text: b.content });
        else if (b.type === 'tool') {
          const tool = parseToolBlock(b.content);
          if (tool) blocks.push(tool);
        }
      }
      if (blocks.length > 0) restored.push({ role: 'assistant', blocks });
    }
  }
  return restored;
}

export function applyEvent(blocks: Block[], event: ChatEvent): Block[] {
  const last = blocks.at(-1);
  switch (event.type) {
    case 'thought_delta':
      return last?.type === 'thought'
        ? replacingLast(blocks, { ...last, text: last.text + event.text })
        : [...blocks, { type: 'thought', text: event.text }];

    case 'text_delta':
      return last?.type === 'answer'
        ? replacingLast(blocks, { ...last, text: last.text + event.text })
        : [...blocks, { type: 'answer', text: event.text }];

    case 'tool_start':
      return [
        ...blocks,
        { type: 'tool', names: event.name, args: event.args, results: event.name.map(() => null) },
      ];

    // The round a result belongs to is always the last block: the model cannot speak again
    // until every call of the round has reported.
    case 'tool_result':
      return last?.type === 'tool'
        ? replacingLast(blocks, { ...last, results: last.results.with(event.index, event.result) })
        : blocks;

    default:
      return blocks;
  }
}
