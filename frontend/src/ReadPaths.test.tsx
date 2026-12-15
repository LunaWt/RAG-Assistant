// @vitest-environment jsdom
import { StrictMode } from 'react';
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { FileInfo } from './api';
import { applyEvent } from './blocks';
import { filterAndSortFiles, groupFiles } from './lists';
import { AssistantMessage } from './Message';
import type { Block } from './types';

const parse = vi.hoisted(() => vi.fn((source: string) => source));
vi.mock('react-markdown', () => ({
  default: ({ children }: { children: string }) => parse(children),
}));

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  parse.mockClear();
});

it('does not reparse settled Markdown on parent renders, and does update on streamed data', () => {
  const view = (blocks: Block[], streaming = false) => (
    <StrictMode><AssistantMessage blocks={blocks} streaming={streaming} /></StrictMode>
  );
  const initial: Block[] = [
    { type: 'thought', text: 'Notes' },
    { type: 'answer', text: 'First' },
  ];
  const { rerender } = render(view(initial));
  const summary = screen.getByText('Reasoning');
  summary.click();
  const details = summary.closest('details')!;
  expect(details.open).toBe(true);
  parse.mockClear();
  rerender(view(initial));
  expect(parse).not.toHaveBeenCalled();
  rerender(view(applyEvent(initial, { type: 'text_delta', text: ' update' }), true));
  expect(screen.getByText('First update')).toBeTruthy();
  expect(parse).toHaveBeenCalledWith('First update');
  expect(parse).not.toHaveBeenCalledWith('Notes');
  expect(details.open).toBe(true);
});

it('tracks streaming changes even when the block reference stays the same', () => {
  const blocks: Block[] = [{ type: 'thought', text: 'Working' }];
  const { rerender } = render(<AssistantMessage blocks={blocks} streaming />);
  expect(screen.getByText('Thinking…')).toBeTruthy();
  rerender(<AssistantMessage blocks={blocks} />);
  expect(screen.queryByText('Thinking…')).toBeNull();
  expect(screen.getByText('Working')).toBeTruthy();
});

it('parses each available timestamp at most once per file sort or grouping', () => {
  const now = Date.parse('2026-10-12T00:00:00Z');
  const files: FileInfo[] = [365, 4, 8, 7, 0, 30, 1, -1, 200].map(days => Object.freeze({
    name: String(days), type: 'pdf', size: days + 1,
    uploaded_at: new Date(now - days * 86_400_000).toISOString(),
  }));
  files.push({ name: 'No date', type: 'md', size: 0, uploaded_at: null });
  Object.freeze(files);
  const spy = vi.spyOn(Date, 'parse');
  const sorted = filterAndSortFiles(files, { type: null, sortBy: 'date', query: '' });
  expect(sorted.map(f => f.name)).toEqual(['-1', '0', '1', '4', '7', '8', '30', '200', '365', 'No date']);
  expect(spy.mock.calls.length).toBeLessThanOrEqual(9);
  spy.mockClear();
  expect(groupFiles(sorted, 'date', now).map(g => g.files.map(f => f.name))).toEqual([
    ['-1', '0'], ['1', '4'], ['7', '8'], ['30', '200'], ['365'], ['No date'],
  ]);
  expect(spy.mock.calls.length).toBeLessThanOrEqual(9);
  spy.mockClear();
  expect(groupFiles(files, 'type').map(g => g.heading)).toEqual(['MD', 'PDF']);
  expect(filterAndSortFiles(files, { type: 'md', sortBy: 'size', query: ' DaTe ' })).toEqual([files.at(-1)]);
  expect(spy).not.toHaveBeenCalled();
});
