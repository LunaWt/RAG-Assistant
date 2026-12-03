import { useCallback, useEffect, useRef, useState } from 'react';
import { createSession, getSessionMessages, HttpError } from './api';
import { applyEvent, restoreMessages } from './blocks';
import { streamChat } from './stream';
import type { Block, ChatMessage } from './types';

/** A question that got no answer, kept so Retry can send it again in the same session. */
export type Unanswered = { query: string; error: string | null };

export type SessionView = {
  messages: ChatMessage[];
  live: Block[] | null;
  unanswered: Unanswered | null;
  streaming: boolean;
  loading: boolean;
  loadError: string | null;
  notFound: boolean;
  draft: string;
};

type SessionState = {
  messages: ChatMessage[];
  live: Block[] | null;
  unanswered: Unanswered | null;
  loading: boolean;
  loadError: string | null;
  notFound: boolean;
  loaded: boolean;
};

const EMPTY_SESSION: SessionState = {
  messages: [],
  live: null,
  unanswered: null,
  loading: false,
  loadError: null,
  notFound: false,
  loaded: false,
};

export type Chat = {
  view: (sessionId: number | null) => SessionView;
  streamingIds: Set<number>;
  creating: boolean;
  createError: string | null;
  setDraft: (sessionId: number | null, text: string) => void;
  loadSession: (sessionId: number, force?: boolean) => void;
  send: (sessionId: number | null) => void;
  retry: (sessionId: number) => void;
  stop: (sessionId: number) => void;
  dropSession: (sessionId: number) => void;
};

const draftKey = (sessionId: number | null) => (sessionId === null ? 'new' : String(sessionId));

const isAbortError = (error: unknown) =>
  typeof error === 'object' && error !== null && 'name' in error && error.name === 'AbortError';

/**
 * Per-session conversations and in-flight streams. App owns this above the router, so
 * switching chats or screens never aborts an answer that is still streaming.
 */
export function useChat({
  onSessionsChanged,
  onNavigateToSession,
}: {
  onSessionsChanged: () => void;
  onNavigateToSession: (sessionId: number) => void;
}): Chat {
  const [bySession, setBySession] = useState<Record<number, SessionState>>({});
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const aborts = useRef<Map<number, AbortController>>(new Map());
  const loadAborts = useRef<Map<number, AbortController>>(new Map());
  const loadedIds = useRef<Set<number>>(new Set());
  const loadingIds = useRef<Set<number>>(new Set());
  const titleTimers = useRef<Set<ReturnType<typeof setTimeout>>>(new Set());
  const bySessionRef = useRef(bySession);
  const draftsRef = useRef(drafts);
  const creatingRef = useRef(creating);
  const callbacksRef = useRef({ onSessionsChanged, onNavigateToSession });

  useEffect(() => {
    bySessionRef.current = bySession;
  }, [bySession]);

  useEffect(() => {
    draftsRef.current = drafts;
  }, [drafts]);

  useEffect(() => {
    creatingRef.current = creating;
  }, [creating]);

  useEffect(() => {
    callbacksRef.current = { onSessionsChanged, onNavigateToSession };
  }, [onSessionsChanged, onNavigateToSession]);

  useEffect(() => {
    const streamMap = aborts.current;
    const loadMap = loadAborts.current;
    const loading = loadingIds.current;
    const timers = titleTimers.current;
    return () => {
      for (const controller of streamMap.values()) controller.abort();
      for (const controller of loadMap.values()) controller.abort();
      for (const timer of timers) clearTimeout(timer);
      streamMap.clear();
      loadMap.clear();
      loading.clear();
      timers.clear();
    };
  }, []);

  const patchSession = useCallback(
    (sessionId: number, update: (current: SessionState) => SessionState) => {
      setBySession((prev) => {
        const current = prev[sessionId] ?? EMPTY_SESSION;
        return { ...prev, [sessionId]: update(current) };
      });
    },
    [],
  );

  const scheduleTitleRefresh = useCallback(() => {
    const timer = setTimeout(() => {
      titleTimers.current.delete(timer);
      callbacksRef.current.onSessionsChanged();
    }, 2500);
    titleTimers.current.add(timer);
  }, []);

  const streamIntoSession = useCallback(
    async (sessionId: number, query: string, options: { retry: boolean; isFirstMessage: boolean }) => {
      const fail = (error: string | null) => {
        patchSession(sessionId, (cur) => ({
          ...cur,
          unanswered: { query, error },
          live: null,
        }));
      };

      // `blocks` is the source of truth while the stream runs; state mirrors it for render.
      let blocks: Block[] = [];
      patchSession(sessionId, (cur) => ({
        ...cur,
        unanswered: null,
        live: blocks,
      }));

      const controller = new AbortController();
      aborts.current.set(sessionId, controller);
      if (options.isFirstMessage) scheduleTitleRefresh();

      try {
        for await (const event of streamChat(query, [], controller.signal, {
          sessionId,
          retry: options.retry,
        })) {
          if (aborts.current.get(sessionId) !== controller) return;
          if (event.type === 'error') {
            fail(event.message);
            return;
          }
          if (event.type === 'done') {
            const finished = blocks;
            patchSession(sessionId, (cur) => ({
              ...cur,
              messages: [...cur.messages, { role: 'assistant', blocks: finished }],
              live: null,
              unanswered: null,
            }));
            callbacksRef.current.onSessionsChanged();
            return;
          }
          blocks = event.type === 'stream_reset' ? [] : applyEvent(blocks, event);
          patchSession(sessionId, (cur) => ({ ...cur, live: blocks }));
        }
        if (aborts.current.get(sessionId) !== controller) return;
        fail('The answer did not finish, so it was not kept.');
      } catch (failure) {
        if (aborts.current.get(sessionId) !== controller) return;
        if (controller.signal.aborted) {
          fail(null);
        } else if (failure instanceof HttpError && failure.status === 404) {
          loadedIds.current.delete(sessionId);
          patchSession(sessionId, (cur) => ({
            ...cur,
            live: null,
            unanswered: null,
            notFound: true,
            loadError: 'Session not found.',
          }));
          callbacksRef.current.onSessionsChanged();
        } else {
          fail(failure instanceof Error ? failure.message : String(failure));
        }
      } finally {
        if (aborts.current.get(sessionId) === controller) {
          aborts.current.delete(sessionId);
          patchSession(sessionId, (cur) => (cur.live !== null ? { ...cur, live: null } : cur));
        }
      }
    },
    [patchSession, scheduleTitleRefresh],
  );

  const loadSession = useCallback(
    (sessionId: number, force = false) => {
      if (!force && (loadedIds.current.has(sessionId) || loadingIds.current.has(sessionId))) {
        return;
      }
      loadAborts.current.get(sessionId)?.abort();
      const controller = new AbortController();
      loadAborts.current.set(sessionId, controller);
      loadingIds.current.add(sessionId);

      patchSession(sessionId, (cur) => ({
        ...cur,
        loading: true,
        loadError: null,
        notFound: false,
      }));

      getSessionMessages(sessionId, controller.signal).then(
        (detail) => {
          if (loadAborts.current.get(sessionId) !== controller) return;
          loadingIds.current.delete(sessionId);
          loadedIds.current.add(sessionId);
          loadAborts.current.delete(sessionId);
          patchSession(sessionId, (cur) => ({
            ...cur,
            messages: restoreMessages(detail.messages),
            loading: false,
            loadError: null,
            notFound: false,
            loaded: true,
          }));
        },
        (error: unknown) => {
          if (loadAborts.current.get(sessionId) !== controller) return;
          loadingIds.current.delete(sessionId);
          loadAborts.current.delete(sessionId);
          if (isAbortError(error)) return;
          const notFound = error instanceof HttpError && error.status === 404;
          const message = error instanceof Error ? error.message : String(error);
          patchSession(sessionId, (cur) => ({
            ...cur,
            loading: false,
            loadError: notFound ? 'Session not found.' : message,
            notFound,
          }));
        },
      );
    },
    [patchSession],
  );

  const setDraft = useCallback((sessionId: number | null, text: string) => {
    const key = draftKey(sessionId);
    setDrafts((prev) => ({ ...prev, [key]: text }));
    if (sessionId === null) setCreateError(null);
  }, []);

  const send = useCallback(
    (sessionId: number | null) => {
      const key = draftKey(sessionId);
      const query = (draftsRef.current[key] ?? '').trim();
      if (!query) return;

      if (sessionId === null) {
        if (creatingRef.current) return;
        creatingRef.current = true;
        setCreating(true);
        setCreateError(null);
        setDrafts((prev) => ({ ...prev, new: '' }));

        void createSession().then(
          (created) => {
            creatingRef.current = false;
            setCreating(false);
            loadedIds.current.add(created.id);
            setBySession((prev) => ({
              ...prev,
              [created.id]: {
                messages: [{ role: 'user', content: query }],
                live: [],
                unanswered: null,
                loading: false,
                loadError: null,
                notFound: false,
                loaded: true,
              },
            }));
            callbacksRef.current.onNavigateToSession(created.id);
            callbacksRef.current.onSessionsChanged();
            void streamIntoSession(created.id, query, { retry: false, isFirstMessage: true });
          },
          (error: unknown) => {
            creatingRef.current = false;
            setCreating(false);
            // Restore the unsent text so the user does not lose what they typed.
            setDrafts((prev) => ({ ...prev, new: prev.new || query }));
            setCreateError(error instanceof Error ? error.message : String(error));
          },
        );
        return;
      }

      const current = bySessionRef.current[sessionId];
      if (!current || !current.loaded || current.loading || current.live !== null || aborts.current.has(sessionId)) {
        return;
      }
      const isFirstMessage = current.messages.length === 0;
      setDrafts((prev) => ({ ...prev, [key]: '' }));
      patchSession(sessionId, (cur) => ({
        ...cur,
        messages: [...cur.messages, { role: 'user', content: query }],
        unanswered: null,
      }));
      void streamIntoSession(sessionId, query, { retry: false, isFirstMessage });
    },
    [patchSession, streamIntoSession],
  );

  const retry = useCallback(
    (sessionId: number) => {
      const current = bySessionRef.current[sessionId];
      if (!current?.unanswered || current.live !== null || aborts.current.has(sessionId)) return;
      void streamIntoSession(sessionId, current.unanswered.query, {
        retry: true,
        isFirstMessage: false,
      });
    },
    [streamIntoSession],
  );

  const stop = useCallback((sessionId: number) => {
    aborts.current.get(sessionId)?.abort();
    void fetch(`/api/sessions/${sessionId}/stop`, { method: 'POST' }).catch(() => {});
  }, []);

  /** Drops local cache/draft and cancels any active load or stream after a session is deleted. */
  const dropSession = useCallback((sessionId: number) => {
    // Delete from the map before aborting so the rejected stream/load exits quietly without
    // recreating an entry in bySession.
    const streamController = aborts.current.get(sessionId);
    aborts.current.delete(sessionId);
    streamController?.abort();

    const loadController = loadAborts.current.get(sessionId);
    loadAborts.current.delete(sessionId);
    loadController?.abort();

    loadedIds.current.delete(sessionId);
    loadingIds.current.delete(sessionId);

    setBySession((prev) => {
      if (!(sessionId in prev)) return prev;
      const next = { ...prev };
      delete next[sessionId];
      return next;
    });
    const key = draftKey(sessionId);
    setDrafts((prev) => {
      if (!(key in prev)) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  }, []);

  const streamingIds = new Set<number>();
  for (const [id, state] of Object.entries(bySession)) {
    if (state.live !== null) streamingIds.add(Number(id));
  }

  const view = (sessionId: number | null): SessionView => {
    const draft = drafts[draftKey(sessionId)] ?? '';
    if (sessionId === null) {
      return {
        messages: [],
        live: null,
        unanswered: null,
        streaming: false,
        loading: false,
        loadError: null,
        notFound: false,
        draft,
      };
    }
    const state = bySession[sessionId];
    if (!state) {
      return {
        messages: [],
        live: null,
        unanswered: null,
        streaming: false,
        loading: true,
        loadError: null,
        notFound: false,
        draft,
      };
    }
    return {
      messages: state.messages,
      live: state.live,
      unanswered: state.unanswered,
      streaming: state.live !== null,
      loading: state.loading,
      loadError: state.loadError,
      notFound: state.notFound,
      draft,
    };
  };

  return {
    view,
    streamingIds,
    creating,
    createError,
    setDraft,
    loadSession,
    send,
    retry,
    stop,
    dropSession,
  };
}
