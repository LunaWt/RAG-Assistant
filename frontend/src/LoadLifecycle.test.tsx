// @vitest-environment jsdom
import { StrictMode } from 'react';
import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useChat } from './useChat';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function fixture() {
  const calls: { signal: AbortSignal; finish: (text: string, status?: number) => void }[] = [];
  vi.stubGlobal('fetch', (url: string, init: RequestInit) => {
    expect(url).toBe('/api/sessions/7/messages');
    return new Promise<Response>(resolve => {
      calls.push({
        signal: init.signal!,
        finish: (text, status = 200) =>
          resolve(new Response(JSON.stringify({
            id: 7,
            title: 'Sample',
            messages: [{ role: 'user', blocks: [{ type: 'user-query', content: text }] }],
          }), { status })),
      });
    });
  });
  const hook = renderHook(
    () => useChat({ onNavigateToSession: vi.fn(), onSessionsChanged: vi.fn() }),
    { wrapper: StrictMode },
  );
  return { ...hook, calls };
}

it('coalesces reads, discards late results, and keeps loaded and in-flight states distinct', async () => {
  const { result, calls } = fixture();
  expect(result.current.view(null).loading).toBe(false);
  expect(result.current.view(7).loading).toBe(true);
  act(() => {
    result.current.loadSession(7);
    result.current.loadSession(7);
  });
  expect(calls).toHaveLength(1);
  act(() => result.current.loadSession(7, true));
  expect(calls[0].signal.aborted).toBe(true);
  expect(calls[1].signal.aborted).toBe(false);
  await act(async () => calls[0].finish('stale'));
  expect(result.current.view(7).messages).toEqual([]);
  act(() => result.current.loadSession(7));
  expect(calls).toHaveLength(2);
  await act(async () => calls[1].finish('current'));
  expect(result.current.view(7).messages).toEqual([{ role: 'user', content: 'current' }]);
  expect(result.current.view(7).loading).toBe(false);
  act(() => result.current.loadSession(7));
  expect(calls).toHaveLength(2);
});

it('permits a fresh load after a failure or drop, and cancels in-flight reads on unmount', async () => {
  const { result, calls, unmount } = fixture();
  act(() => result.current.loadSession(7));
  await act(async () => calls[0].finish('offline', 503));
  expect(result.current.view(7).loadError).toContain('503');
  act(() => result.current.loadSession(7));
  expect(calls).toHaveLength(2);
  act(() => result.current.dropSession(7));
  expect(calls[1].signal.aborted).toBe(true);
  await act(async () => calls[1].finish('stale'));
  expect(result.current.view(7).messages).toEqual([]);
  act(() => result.current.loadSession(7));
  expect(calls).toHaveLength(3);
  unmount();
  expect(calls[2].signal.aborted).toBe(true);
});
