// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Loaded, SessionInfo } from './api';
import { SessionsScreen } from './SessionsScreen';

// Shaped as GET /sessions sends them (list_chat_sessions in app/main.py).
const SESSIONS: SessionInfo[] = [
  {
    id: 10,
    title: 'RAG architecture',
    created_at: '2026-11-20T10:00:00+00:00',
    pinned: true,
    last_activity: '2026-11-21T12:00:00+00:00',
  },
  {
    id: 11,
    title: 'RoPE frequencies',
    created_at: '2026-11-21T11:00:00+00:00',
    pinned: false,
    last_activity: '2026-11-21T11:30:00+00:00',
  },
  {
    id: 12,
    title: 'New chat',
    created_at: '2026-11-21T09:00:00+00:00',
    pinned: false,
    last_activity: null,
  },
];

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

type RecordedRequest = {
  method: string;
  url: string;
  body: unknown;
};

function server() {
  const requests: RecordedRequest[] = [];
  const open: ((response: Response) => void)[] = [];
  vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
    const raw = typeof init?.body === 'string' ? JSON.parse(init.body) : null;
    requests.push({ method: init?.method ?? 'GET', url, body: raw });
    return new Promise<Response>((resolve) => open.push(resolve));
  });
  const answer = (response: Response) => open.shift()?.(response);
  return { requests, answer };
}

const loaded = (data: SessionInfo[] = SESSIONS): Loaded<SessionInfo[]> => ({
  data,
  error: null,
  reload: vi.fn(),
});

const row = (title: string) => within(screen.getByRole('listitem', { name: title }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('SessionsScreen', () => {
  it('filters by search and pinned toggle, and falls back to All when the last pin disappears', () => {
    const first = loaded();
    const { rerender } = render(<SessionsScreen sessions={first} />);

    expect(screen.getByRole('heading', { name: 'Pinned · 1' })).toBeTruthy();
    expect(screen.getByRole('heading', { name: 'Recent · 2' })).toBeTruthy();
    expect(row('RAG architecture').getByRole('link', { name: 'RAG architecture' }).getAttribute('href')).toBe(
      '#/chat/10',
    );
    expect(row('New chat').getByText('No messages')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Pinned' }));
    expect(screen.getByRole('listitem', { name: 'RAG architecture' })).toBeTruthy();
    expect(screen.queryByRole('listitem', { name: 'RoPE frequencies' })).toBeNull();

    // Unpinning the last pinned session removes the Show toggle and must reveal remaining rows.
    const unpinned = SESSIONS.map((s) => ({ ...s, pinned: false }));
    rerender(<SessionsScreen sessions={loaded(unpinned)} />);
    expect(screen.queryByRole('group', { name: 'Filter' })).toBeNull();
    expect(screen.getByRole('listitem', { name: 'RoPE frequencies' })).toBeTruthy();

    fireEvent.change(screen.getByRole('searchbox', { name: 'Search sessions' }), {
      target: { value: 'rope' },
    });
    expect(screen.getByRole('listitem', { name: 'RoPE frequencies' })).toBeTruthy();
    expect(screen.queryByRole('listitem', { name: 'RAG architecture' })).toBeNull();
  });

  it('pins and unpins via PUT /api/sessions/{id} and reloads', async () => {
    const { requests, answer } = server();
    const sessions = loaded();
    render(<SessionsScreen sessions={sessions} />);

    fireEvent.click(row('RoPE frequencies').getByRole('button', { name: 'Pin' }));
    expect(requests).toEqual([{ method: 'PUT', url: '/api/sessions/11', body: { pinned: true } }]);

    answer(json(200, { id: 11, title: 'RoPE frequencies', pinned: true }));
    await waitFor(() => expect(sessions.reload).toHaveBeenCalledTimes(1));

    fireEvent.click(row('RAG architecture').getByRole('button', { name: 'Unpin' }));
    expect(requests[1]).toEqual({ method: 'PUT', url: '/api/sessions/10', body: { pinned: false } });
    answer(json(200, { id: 10, title: 'RAG architecture', pinned: false }));
    await waitFor(() => expect(sessions.reload).toHaveBeenCalledTimes(2));
  });

  it('validates inline rename, supports Escape cancel, and saves trimmed titles', async () => {
    const { requests, answer } = server();
    const sessions = loaded();
    render(<SessionsScreen sessions={sessions} />);

    fireEvent.click(row('RoPE frequencies').getByRole('button', { name: 'Rename' }));
    const input = screen.getByRole<HTMLInputElement>('textbox', { name: 'Session title' });
    expect(input.value).toBe('RoPE frequencies');

    // Blank title fails locally without sending a request.
    fireEvent.change(input, { target: { value: '   ' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(screen.getByText('Title cannot be empty')).toBeTruthy();
    expect(requests).toEqual([]);

    // Escape closes edit mode and clears the error.
    fireEvent.keyDown(input, { key: 'Escape' });
    expect(screen.queryByRole('textbox', { name: 'Session title' })).toBeNull();
    expect(screen.queryByText('Title cannot be empty')).toBeNull();

    // Unchanged trimmed title closes without a PUT.
    fireEvent.click(row('RoPE frequencies').getByRole('button', { name: 'Rename' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Session title' }), {
      target: { value: '  RoPE frequencies  ' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(requests).toEqual([]);
    expect(screen.queryByRole('textbox', { name: 'Session title' })).toBeNull();

    // Valid new title sends trimmed PUT and reloads.
    fireEvent.click(row('RoPE frequencies').getByRole('button', { name: 'Rename' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Session title' }), {
      target: { value: '  RoPE in JAX  ' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(requests).toEqual([
      { method: 'PUT', url: '/api/sessions/11', body: { title: 'RoPE in JAX' } },
    ]);

    answer(json(200, { id: 11, title: 'RoPE in JAX', pinned: false }));
    await waitFor(() => expect(sessions.reload).toHaveBeenCalledTimes(1));
    expect(screen.queryByRole('textbox', { name: 'Session title' })).toBeNull();
  });

  it('asks before deleting, locks other deletes while in flight, notifies onDeleted, and treats 404 as gone', async () => {
    const { requests, answer } = server();
    const sessions = loaded();
    const onDeleted = vi.fn();
    render(<SessionsScreen sessions={sessions} onDeleted={onDeleted} />);

    // Cancel sends nothing.
    fireEvent.click(row('RAG architecture').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('RAG architecture').getByRole('button', { name: 'No' }));
    expect(requests).toEqual([]);

    // Confirmed delete locks other rows and notifies parent on 200.
    fireEvent.click(row('RoPE frequencies').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('RoPE frequencies').getByRole('button', { name: 'Yes' }));

    expect(requests).toEqual([{ method: 'DELETE', url: '/api/sessions/11', body: null }]);
    expect(row('RoPE frequencies').getByText('Deleting…')).toBeTruthy();
    expect(
      row('RAG architecture').getByRole<HTMLButtonElement>('button', { name: 'Delete' }).disabled,
    ).toBe(true);

    answer(json(200, { status: 'success', id: 11 }));
    await waitFor(() => expect(onDeleted).toHaveBeenCalledWith(11));
    expect(sessions.reload).toHaveBeenCalledTimes(1);

    // 404 still cleans local state + reloads with no error shown.
    fireEvent.click(row('New chat').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('New chat').getByRole('button', { name: 'Yes' }));
    answer(json(404, { detail: 'Session not found: 12' }));
    await waitFor(() => expect(onDeleted).toHaveBeenCalledWith(12));
    expect(sessions.reload).toHaveBeenCalledTimes(2);
    expect(screen.queryByText('Session not found: 12')).toBeNull();

    // 500 surfaces error and does not call onDeleted.
    fireEvent.click(row('RAG architecture').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('RAG architecture').getByRole('button', { name: 'Yes' }));
    answer(json(500, { detail: 'Database locked' }));
    expect(await screen.findByText('Database locked')).toBeTruthy();
    expect(onDeleted).not.toHaveBeenCalledWith(10);
  });

  it('renames and deletes without showing and silently reloads the window.', async () => {
    const { answer } = server();
    const sessions = loaded()
    const onDeleted = vi.fn();
    render(<SessionsScreen sessions={sessions} onDeleted={onDeleted} />);

    fireEvent.click(row('New chat').getByRole('button', { name: 'Pin' }));
    answer(json(404, { detail: 'Session not found: 12' }));
    await waitFor(() => expect(sessions.reload).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(onDeleted).toHaveBeenCalledWith(12));
    expect(screen.queryByText('Session not found: 12')).toBeNull()

    fireEvent.click(row('New chat').getByRole('button', { name: 'Rename' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Session title' }), {
      target: { value: 'JAX' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    answer(json(404, { detail: 'Session not found: 12' }));
    await waitFor(() => expect(sessions.reload).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(onDeleted).toHaveBeenCalledTimes(2));
    expect(screen.queryByText('Session not found: 12')).toBeNull()
    
  });
  
  it('Sessions with same names differs by id, sessions with unique name doesnt have id inside listitem', async () => {
    const sessions = loaded([...SESSIONS, {
    id: 13,
    title: 'New chat',
    created_at: '2026-11-21T12:00:00+00:00',
    pinned: false,
    last_activity: null,
    }])
    render(<SessionsScreen sessions={sessions} />)
    expect(row('New chat (#12)').getByRole('link', { name: 'New chat' }).getAttribute('href')).toBe('#/chat/12',);
    expect(row('New chat (#13)').getByRole('link', { name: 'New chat' }).getAttribute('href')).toBe('#/chat/13',);
    expect(row('RoPE frequencies')).toBeTruthy();
  })
});