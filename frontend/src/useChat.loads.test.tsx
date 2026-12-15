// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { useChat } from './useChat';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function sessions() {
  const pending: {
    path: string;
    signal: AbortSignal;
    resolve: (response: Response) => void;
  }[] = [];
  vi.stubGlobal('fetch', (path: string, init: { signal: AbortSignal }) =>
    new Promise<Response>((resolve) => {
      pending.push({ path, signal: init.signal, resolve });
    }),
  );
  const { result, unmount } = renderHook(
    () => useChat({ onNavigateToSession: vi.fn(), onSessionsChanged: vi.fn() }),
    { wrapper: StrictMode },
  );
  const load = (id: number, force = false) => act(() => result.current.loadSession(id, force));
  const finish = (index: number, question: string) =>
    act(async () => {
      pending[index].resolve(Response.json({
        id: 1, title: 'History',
        messages: [{ role: 'user', blocks: [{ type: 'user-query', content: question }] }],
      }));
    });
  return { result, unmount, pending, load, finish };
}

it('coalesces independent loads, including stale completions during a force refresh', async () => {
  const { pending, load, finish, result } = sessions();
  load(1);
  load(2);
  load(1);
  expect(pending.map((p) => p.path)).toEqual(['/api/sessions/1/messages', '/api/sessions/2/messages']);
  load(1, true);
  expect(pending[0].signal.aborted).toBe(true);
  expect(pending[1].signal.aborted).toBe(false);
  await finish(0, 'Stale');
  expect(result.current.view(1).loading).toBe(true);
  load(1);
  expect(pending).toHaveLength(3);
  await finish(2, 'Current');
  expect(result.current.view(1).messages).toEqual([{ role: 'user', content: 'Current' }]);
  load(1);
  expect(pending).toHaveLength(3);
  expect(result.current.view(2).loading).toBe(true);
});

it('allows retry after failure and ignores a late response from a dropped session', async () => {
  const { pending, load, result, finish, unmount } = sessions();
  load(1);
  await act(async () => {
    pending[0].resolve(Response.json({ detail: 'not found' }, { status: 404 }));
  });
  expect(result.current.view(1).notFound).toBe(true);
  load(1);
  expect(pending).toHaveLength(2);
  act(() => result.current.dropSession(1));
  expect(pending[1].signal.aborted).toBe(true);
  load(1);
  await finish(1, 'Dropped');
  expect(result.current.view(1).messages).toEqual([]);
  expect(result.current.view(1).loading).toBe(true);
  unmount();
  expect(pending[2].signal.aborted).toBe(true);
});
