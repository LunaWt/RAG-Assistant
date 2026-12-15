import * as stylex from '@stylexjs/stylex';
import { memo, useEffect, useRef } from 'react';
import { AssistantMessage, UserMessage } from './Message';
import { colors } from './tokens.stylex';
import { UploadList, UploadPicker } from './UploadList';
import type { Uploads } from './uploads';
import type { ChatMessage } from './types';
import type { Chat } from './useChat';

const styles = stylex.create({
  screen: {
    display: 'flex',
    flexDirection: 'column',
    height: '100%',
    minWidth: 0,
  },
  // The whole width scrolls, so the scrollbar sits at the window edge, not beside the column.
  scroller: {
    flex: 1,
    overflowY: 'auto',
    '::-webkit-scrollbar': { width: 8 },
    '::-webkit-scrollbar-thumb': { backgroundColor: colors.lineStrong, borderRadius: 4 },
  },
  timeline: {
    boxSizing: 'border-box',
    width: '100%',
    maxWidth: '64rem',
    marginInline: 'auto',
    paddingInline: '1rem',
    paddingBlock: '1.5rem',
    display: 'flex',
    flexDirection: 'column',
    gap: '1.25rem',
  },
  greeting: {
    textAlign: 'center',
    fontFamily: 'ui-serif, Georgia, Cambria, "Times New Roman", serif',
    fontWeight: 400,
    fontSize: '2.25rem',
    marginBlock: '3rem',
  },
  notice: { display: 'flex', alignItems: 'center', gap: '0.75rem', fontSize: '0.9rem' },
  error: { color: colors.danger },
  stopped: { color: colors.muted },
  retry: {
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 8,
    paddingBlock: '0.3rem',
    paddingInline: '0.8rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: colors.text,
    fontSize: '0.85rem',
    textDecoration: 'none',
    cursor: 'pointer',
  },
  composerWrap: {
    width: '100%',
    maxWidth: '64rem',
    marginInline: 'auto',
    paddingInline: '1rem',
    paddingBottom: '1.25rem',
    boxSizing: 'border-box',
  },
  composer: {
    display: 'flex',
    flexDirection: 'column',
    gap: '0.5rem',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 18,
    backgroundColor: colors.surface,
    boxShadow: '0 1px 0 #141414',
    paddingBlock: '0.75rem',
    paddingInline: '0.9rem',
  },
  input: {
    resize: 'none',
    borderStyle: 'none',
    outline: 'none',
    backgroundColor: 'transparent',
    color: colors.text,
    fontSize: '1rem',
    fontFamily: 'inherit',
    lineHeight: 1.5,
    paddingInline: '0.25rem',
  },
  uploads: { marginBottom: '0.5rem' },
  actions: { display: 'flex', justifyContent: 'space-between' },
  attach: { width: '2rem', height: '2rem', paddingInline: 0, fontSize: '1.1rem', lineHeight: 1 },
  button: {
    borderRadius: 8,
    borderStyle: 'none',
    paddingBlock: '0.4rem',
    paddingInline: '0.9rem',
    fontSize: '0.9rem',
    fontWeight: 500,
    cursor: { default: 'pointer', ':disabled': 'default' },
  },
  send: {
    backgroundColor: { default: colors.accent, ':disabled': colors.raised },
    color: { default: colors.page, ':disabled': colors.muted },
  },
  stop: { backgroundColor: colors.raised, color: colors.text },
});

// Appending a question or answer retains the references of all earlier rows.
const SavedRow = memo(function SavedRow({ message }: { message: ChatMessage }) {
  return message.role === 'user' ? (
    <UserMessage text={message.content} />
  ) : (
    <AssistantMessage blocks={message.blocks} />
  );
});

// useChat replaces messages on restore or commit, not for each draft character or
// stream delta. Keep live output outside this boundary so it always updates.
const SavedHistory = memo(function SavedHistory({ messages }: { messages: ChatMessage[] }) {
  return messages.map((message, index) => <SavedRow key={index} message={message} />);
});

export function ChatScreen({ chat, uploads, sessionId }: {
  chat: Chat;
  uploads: Uploads;
  sessionId: number | null;
}) {
  const { loadSession } = chat;
  const { messages, live, unanswered, streaming, loading, loadError, notFound, draft } =
    chat.view(sessionId);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (sessionId !== null) loadSession(sessionId);
  }, [loadSession, sessionId]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'end' });
  }, [sessionId, messages, live, unanswered]);

  const canSend =
    Boolean(draft.trim()) &&
    !streaming &&
    !loading &&
    loadError === null &&
    !(sessionId === null && chat.creating);

  return (
    <div {...stylex.props(styles.screen)}>
      <div {...stylex.props(styles.scroller)}>
        <main {...stylex.props(styles.timeline)}>
          {sessionId !== null && loading && (
            <p {...stylex.props(styles.stopped)}>Loading conversation…</p>
          )}
          {sessionId !== null && loadError !== null && (
            <div {...stylex.props(styles.notice)}>
              <span {...stylex.props(styles.error)}>{loadError}</span>
              {notFound ? (
                <a href="#/" {...stylex.props(styles.retry)}>
                  New chat
                </a>
              ) : (
                <button
                  type="button"
                  {...stylex.props(styles.retry)}
                  onClick={() => chat.loadSession(sessionId, true)}
                >
                  Retry
                </button>
              )}
            </div>
          )}
          {sessionId === null && chat.createError !== null && (
            <div {...stylex.props(styles.notice)}>
              <span {...stylex.props(styles.error)}>
                Could not start a new chat: {chat.createError}
              </span>
            </div>
          )}
          {!loading && loadError === null && messages.length === 0 && !streaming && (
            <h1 {...stylex.props(styles.greeting)}>RAG Agent</h1>
          )}
          <SavedHistory key={sessionId} messages={messages} />
          {live && <AssistantMessage blocks={live} streaming />}
          {unanswered && sessionId !== null && (
            <div {...stylex.props(styles.notice)}>
              <span {...stylex.props(unanswered.error ? styles.error : styles.stopped)}>
                {unanswered.error ?? 'Stopped.'}
              </span>
              <button
                type="button"
                {...stylex.props(styles.retry)}
                onClick={() => chat.retry(sessionId)}
              >
                Retry
              </button>
            </div>
          )}
          <div ref={bottom} />
        </main>
      </div>

      <div {...stylex.props(styles.composerWrap)}>
        {uploads.uploads.length > 0 && (
          <div {...stylex.props(styles.uploads)}>
            <UploadList uploads={uploads} compact />
          </div>
        )}
        <form
          {...stylex.props(styles.composer)}
          onSubmit={(submit) => {
            submit.preventDefault();
            if (canSend) chat.send(sessionId);
          }}
        >
          <textarea
            {...stylex.props(styles.input)}
            value={draft}
            rows={2}
            placeholder="Ask anything…"
            onChange={(change) => chat.setDraft(sessionId, change.target.value)}
            onKeyDown={(key) => {
              // isComposing: an IME is mid-word, so Enter is picking a candidate, not sending.
              if (key.key === 'Enter' && !key.shiftKey && !key.nativeEvent.isComposing) {
                key.preventDefault();
                if (canSend) chat.send(sessionId);
              }
            }}
          />
          <div {...stylex.props(styles.actions)}>
            <UploadPicker uploads={uploads} label="+" title="Attach files" style={styles.attach} />
            {streaming && sessionId !== null ? (
              <button
                type="button"
                {...stylex.props(styles.button, styles.stop)}
                onClick={() => chat.stop(sessionId)}
              >
                Stop
              </button>
            ) : (
              <button
                type="submit"
                {...stylex.props(styles.button, styles.send)}
                disabled={!canSend}
              >
                {sessionId === null && chat.creating ? 'Starting…' : 'Send'}
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
}
