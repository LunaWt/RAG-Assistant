// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { ChatScreen } from './ChatScreen';
import type { ChatMessage } from './types';
import type { Chat, SessionView } from './useChat';

// Count work, not milliseconds. Keep the actual Markdown and live message renderers.
const savedRenders = vi.hoisted(() => vi.fn());
vi.mock('./Message', async (importOriginal) => {
  const original = await importOriginal<typeof import('./Message')>();
  return {
    ...original,
    AssistantMessage(props: Parameters<typeof original.AssistantMessage>[0]) {
      if (!props.streaming) savedRenders();
      return <original.AssistantMessage {...props} />;
    },
  };
});

afterEach(() => {
  cleanup();
  savedRenders.mockClear();
});

const messages: ChatMessage[] = [
  { role: 'user', content: 'Question' },
  { role: 'assistant', blocks: [{ type: 'answer', text: '## Saved' }] },
];

function timeline(view: Partial<SessionView>, sessionId: number = 1) {
  const chat: Chat = {
    view: () => ({
      messages, draft: '', live: null, unanswered: null, streaming: false,
      loading: false, loadError: null, notFound: false, ...view,
    }),
    loadSession: vi.fn(), setDraft: vi.fn(), send: vi.fn(), retry: vi.fn(),
    stop: vi.fn(), dropSession: vi.fn(), streamingIds: new Set(),
    creating: false, createError: null,
  };
  return (
    <StrictMode>
      <ChatScreen
        chat={chat}
        uploads={{ uploads: [], add: vi.fn(), index: vi.fn(), dismiss: vi.fn() }}
        sessionId={sessionId}
      />
    </StrictMode>
  );
}

if (!Element.prototype.scrollIntoView) Element.prototype.scrollIntoView = vi.fn();

it('keeps saved Markdown out of draft and stream updates', () => {
  const { rerender } = render(timeline({}));
  expect(savedRenders).toHaveBeenCalled();
  const initial = savedRenders.mock.calls.length;
  const heading = screen.getByRole('heading', { name: 'Saved' });

  rerender(timeline({ draft: 'Working' }));
  expect(screen.getByDisplayValue('Working')).toBeTruthy();
  for (const text of ['Draft', 'Draft answer']) {
    rerender(timeline({ live: [{ type: 'answer', text }], streaming: true }));
    expect(screen.getByText(text)).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Stop' })).toBeTruthy();
  }
  expect(screen.getByRole('heading', { name: 'Saved' })).toBe(heading);
  expect(savedRenders).toHaveBeenCalledTimes(initial);
});

it('updates after a commit, equal-length history replacement and session switch', () => {
  const { rerender } = render(timeline({}));
  const initial = savedRenders.mock.calls.length;
  rerender(timeline({ messages: [...messages, { role: 'user', content: 'Next' }] }));
  expect(screen.getByText('Next')).toBeTruthy();
  expect(savedRenders).toHaveBeenCalledTimes(initial);
  rerender(timeline({ messages: [...messages, { role: 'user', content: 'Replacement' }] }));
  expect(screen.queryByText('Next')).toBeNull();
  expect(screen.getByText('Replacement')).toBeTruthy();
  expect(savedRenders).toHaveBeenCalledTimes(initial);
  rerender(timeline({ messages: [messages[0], {
    role: 'assistant', blocks: [{ type: 'answer', text: '## Revised' }],
  }] }));
  expect(screen.getByRole('heading', { name: 'Revised' })).toBeTruthy();
  expect(screen.queryByRole('heading', { name: 'Saved' })).toBeNull();
  rerender(timeline({ messages: [] }, 2));
  expect(screen.queryByText('Replacement')).toBeNull();
  expect(screen.queryByRole('heading', { name: 'Saved' })).toBeNull();
  rerender(timeline({}, 1));
  expect(screen.getByRole('heading', { name: 'Saved' })).toBeTruthy();
});
