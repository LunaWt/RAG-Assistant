// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ChatScreen } from './ChatScreen';
import type { Uploads } from './uploads';
import { useChat } from './useChat';

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

/** A controllable NDJSON stream response for POST /api/chat. */
function controllableStream() {
  const encoder = new TextEncoder();
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c;
    },
  });
  return {
    response: new Response(body, { status: 200, headers: { 'Content-Type': 'text/x-ndjson' } }),
    push(event: unknown) {
      controller.enqueue(encoder.encode(`${JSON.stringify(event)}\n`));
    },
    close() {
      controller.close();
    },
  };
}

const emptyUploads = (): Uploads => ({
  uploads: [],
  add: vi.fn(),
  index: vi.fn(),
  dismiss: vi.fn(),
});

function Harness({
  sessionId,
  onSessionsChanged,
  onNavigateToSession,
}: {
  sessionId: number | null;
  onSessionsChanged: () => void;
  onNavigateToSession: (id: number) => void;
}) {
  const chat = useChat({ onSessionsChanged, onNavigateToSession });
  return <ChatScreen chat={chat} uploads={emptyUploads()} sessionId={sessionId} />;
}

// jsdom has no scrollIntoView on Element.
if (!Element.prototype.scrollIntoView) {
  Element.prototype.scrollIntoView = vi.fn();
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('useChat + ChatScreen sessions', () => {
  it('loads saved session history with tool name, args, and hits intact', async () => {
    vi.stubGlobal('fetch', (url: string) => {
      if (url === '/api/sessions/5/messages') {
        return Promise.resolve(
          json(200, {
            id: 5,
            title: 'Analysis of Figure 2',
            messages: [
              { id: 13, role: 'user', blocks: [{ type: 'user-query', content: 'Explain Fig 2' }] },
              {
                id: 14,
                role: 'assistant',
                blocks: [
                  {
                    type: 'tool',
                    content: JSON.stringify({
                      names: ['search_knowledge_base'],
                      args: [{ query: 'Figure 2', filename: 'paper.pdf' }],
                      results: [{ status: 'ok', hits: [{ title: 'paper.pdf', snippet: 'curve L1' }] }],
                    }),
                  },
                  { type: 'answer', content: 'Curve L1 is blue.' },
                ],
              },
            ],
          }),
        );
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    render(
      <StrictMode>
        <Harness sessionId={5} onSessionsChanged={vi.fn()} onNavigateToSession={vi.fn()} />
      </StrictMode>,
    );

    expect(await screen.findByText('Explain Fig 2')).toBeTruthy();
    expect(screen.getByText('Knowledge base')).toBeTruthy();
    expect(screen.getByText('Figure 2 · paper.pdf')).toBeTruthy();
    expect(screen.getByText('1 source')).toBeTruthy();
    expect(screen.getByText('Curve L1 is blue.')).toBeTruthy();
  });

  it('creates a session lazily on first message, navigates to it, and keeps streaming across session switches', async () => {
    const stream1 = controllableStream();
    const chatBodies: unknown[] = [];
    const onSessionsChanged = vi.fn();
    const onNavigate = vi.fn();

    vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
      if (url === '/api/sessions' && init?.method === 'POST') {
        return Promise.resolve(
          json(200, {
            id: 10,
            title: 'New chat',
            created_at: '2026-11-21T17:00:00+00:00',
            pinned: false,
            last_activity: null,
          }),
        );
      }
      if (url === '/api/chat') {
        chatBodies.push(JSON.parse(String(init?.body)));
        return Promise.resolve(stream1.response);
      }
      if (url === '/api/sessions/2/messages') {
        return Promise.resolve(
          json(200, {
            id: 2,
            title: 'Other chat',
            messages: [
              { id: 1, role: 'user', blocks: [{ type: 'user-query', content: 'Old question' }] },
              { id: 2, role: 'assistant', blocks: [{ type: 'answer', content: 'Old answer' }] },
            ],
          }),
        );
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const { rerender } = render(
      <Harness sessionId={null} onSessionsChanged={onSessionsChanged} onNavigateToSession={onNavigate} />,
    );

    const input = screen.getByPlaceholderText('Ask anything…');
    fireEvent.change(input, { target: { value: 'Hello session' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));

    await waitFor(() => expect(onNavigate).toHaveBeenCalledWith(10));
    expect(chatBodies).toEqual([{ query: 'Hello session', history: [], session_id: 10 }]);

    // Navigate to newly created session 10 and push partial delta.
    rerender(<Harness sessionId={10} onSessionsChanged={onSessionsChanged} onNavigateToSession={onNavigate} />);
    stream1.push({ type: 'text_delta', text: 'Part 1 ' });
    expect(await screen.findByText('Part 1')).toBeTruthy();

    // Switch to session 2 while session 10 is still streaming!
    rerender(<Harness sessionId={2} onSessionsChanged={onSessionsChanged} onNavigateToSession={onNavigate} />);
    expect(await screen.findByText('Old answer')).toBeTruthy();

    // Finish session 10 in the background while viewing session 2.
    stream1.push({ type: 'text_delta', text: 'Part 2' });
    stream1.push({ type: 'done' });
    stream1.close();

    // Switch back to session 10 -> full completed answer is waiting without refetching!
    rerender(<Harness sessionId={10} onSessionsChanged={onSessionsChanged} onNavigateToSession={onNavigate} />);
    expect(await screen.findByText('Part 1 Part 2')).toBeTruthy();
    expect(screen.getByText('Hello session')).toBeTruthy();
  });

  it('sends retry: true on Retry without adding a duplicate user bubble, and handles 404 sessions', async () => {
    const chatBodies: unknown[] = [];
    let attempt = 0;

    vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
      if (url === '/api/sessions/5/messages') {
        return Promise.resolve(json(200, { id: 5, title: 'Chat 5', messages: [] }));
      }
      if (url === '/api/sessions/999/messages') {
        return Promise.resolve(json(404, { detail: 'Session not found: 999' }));
      }
      if (url === '/api/chat') {
        attempt += 1;
        chatBodies.push(JSON.parse(String(init?.body)));
        const s = controllableStream();
        if (attempt === 1) {
          s.push({ type: 'error', message: 'Upstream 502' });
        } else {
          s.push({ type: 'text_delta', text: 'Fixed answer' });
          s.push({ type: 'done' });
        }
        s.close();
        return Promise.resolve(s.response);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const { rerender } = render(
      <Harness sessionId={5} onSessionsChanged={vi.fn()} onNavigateToSession={vi.fn()} />,
    );
    await waitFor(() => expect(screen.getByRole('heading', { name: 'RAG Agent' })).toBeTruthy());

    fireEvent.change(screen.getByPlaceholderText('Ask anything…'), { target: { value: 'Try me' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));

    expect(await screen.findByText('Upstream 502')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('Fixed answer')).toBeTruthy();

    expect(screen.getAllByText('Try me')).toHaveLength(1);
    expect(chatBodies).toEqual([
      { query: 'Try me', history: [], session_id: 5 },
      { query: 'Try me', history: [], session_id: 5, retry: true },
    ]);

    rerender(<Harness sessionId={999} onSessionsChanged={vi.fn()} onNavigateToSession={vi.fn()} />);
    expect(await screen.findByText('Session not found.')).toBeTruthy();
    expect(screen.getByRole('link', { name: 'New chat' }).getAttribute('href')).toBe('#/');
  });

  it('dropSession aborts an active stream and clears cache without resurrecting an unanswered state', async () => {
    let streamSignal: AbortSignal | undefined;
    let rejectStream!: (reason: unknown) => void;
    let getCount = 0;

    vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
      if (url === '/api/sessions/5/messages') {
        getCount += 1;
        return Promise.resolve(json(200, { id: 5, title: 'Active chat', messages: [] }));
      }
      if (url === '/api/chat') {
        streamSignal = init?.signal ?? undefined;
        return new Promise<Response>((_resolve, reject) => {
          rejectStream = reject;
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'));
          });
        });
      }
      throw new Error(`unexpected ${url}`);
    });

    function DropHarness({ sessionId }: { sessionId: number | null }) {
      const chat = useChat({ onSessionsChanged: vi.fn(), onNavigateToSession: vi.fn() });
      return (
        <>
          <button type="button" onClick={() => chat.dropSession(5)}>
            Drop 5
          </button>
          <span data-testid="streaming">{[...chat.streamingIds].join(',')}</span>
          <ChatScreen chat={chat} uploads={emptyUploads()} sessionId={sessionId} />
        </>
      );
    }

    const { rerender } = render(<DropHarness sessionId={5} />);
    await waitFor(() => expect(screen.getByRole('heading', { name: 'RAG Agent' })).toBeTruthy());

    fireEvent.change(screen.getByPlaceholderText('Ask anything…'), { target: { value: 'Hello?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    await waitFor(() => expect(screen.getByTestId('streaming').textContent).toBe('5'));

    // Leave the session (e.g., user went to #/sessions) and drop it while still streaming.
    rerender(<DropHarness sessionId={null} />);
    fireEvent.click(screen.getByRole('button', { name: 'Drop 5' }));

    expect(streamSignal?.aborted).toBe(true);
    expect(screen.getByTestId('streaming').textContent).toBe('');
    // Flush microtasks from the aborted stream promise.
    rejectStream(new DOMException('Aborted', 'AbortError'));
    await waitFor(() => expect(screen.getByTestId('streaming').textContent).toBe(''));

    // Re-entering session 5 must refetch cleanly instead of showing a stale "Stopped." notice.
    rerender(<DropHarness sessionId={5} />);
    await waitFor(() => expect(getCount).toBe(2));
    expect(screen.queryByText('Stopped.')).toBeNull();
    expect(screen.queryByText('Hello?')).toBeNull();
  });

  it('transitions to notFound and refreshes sessions when POST /api/chat returns 404', async () => {
    const onSessionsChanged = vi.fn();
    vi.stubGlobal('fetch', (url: string) => {
      if (url === '/api/sessions/5/messages') {
        return Promise.resolve(json(200, { id: 5, title: 'Chat 5', messages: [] }));
      }
      if (url === '/api/chat') {
        return Promise.resolve(json(404, { detail: 'Session not found: 5' }));
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    render(<Harness sessionId={5} onSessionsChanged={onSessionsChanged} onNavigateToSession={vi.fn()} />);
    await waitFor(() => expect(screen.getByRole('heading', { name: 'RAG Agent' })).toBeTruthy());

    fireEvent.change(screen.getByPlaceholderText('Ask anything…'), { target: { value: 'Hello?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));

    expect(await screen.findByText('Session not found.')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
    expect(onSessionsChanged).toHaveBeenCalledTimes(1);
  });
});
