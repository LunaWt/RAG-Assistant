import * as stylex from '@stylexjs/stylex';
import { useRef, useState, type ReactNode } from 'react';
import {
  deleteSession,
  HttpError,
  updateSession,
  type Loaded,
  type SessionInfo,
} from './api';
import { filterSessions } from './lists';
import { colors } from './tokens.stylex';

const MAX_TITLE_LENGTH = 60;

const pulse = stylex.keyframes({
  '0%': { opacity: 0.35 },
  '50%': { opacity: 1 },
  '100%': { opacity: 0.35 },
});

const styles = stylex.create({
  scroller: {
    height: '100%',
    overflowY: 'auto',
    '::-webkit-scrollbar': { width: 8 },
    '::-webkit-scrollbar-thumb': { backgroundColor: colors.lineStrong, borderRadius: 4 },
  },
  screen: {
    boxSizing: 'border-box',
    width: '100%',
    maxWidth: '64rem',
    marginInline: 'auto',
    paddingInline: '1rem',
    paddingBlock: '1.5rem',
    display: 'flex',
    flexDirection: 'column',
    gap: '1rem',
  },
  header: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '1rem' },
  title: { margin: 0, fontSize: '1.4rem', fontWeight: 500 },
  newChat: {
    display: 'inline-block',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 8,
    paddingBlock: '0.35rem',
    paddingInline: '0.8rem',
    backgroundColor: { default: colors.surface, ':hover': colors.raised },
    color: colors.text,
    fontSize: '0.9rem',
    textDecoration: 'none',
  },
  note: { margin: 0, color: colors.muted },
  toolbar: { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.75rem' },
  search: {
    flex: 1,
    minWidth: '12rem',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: { default: colors.line, ':focus': colors.lineStrong },
    borderRadius: 8,
    outline: 'none',
    paddingBlock: '0.4rem',
    paddingInline: '0.7rem',
    backgroundColor: colors.surface,
    color: colors.text,
    fontFamily: 'inherit',
    fontSize: '0.92rem',
  },
  choice: { display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.85rem' },
  choiceLabel: { color: colors.muted },
  segments: {
    display: 'flex',
    gap: 2,
    padding: 2,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.line,
    borderRadius: 8,
    backgroundColor: colors.surface,
  },
  segment: {
    borderStyle: 'none',
    borderRadius: 6,
    paddingBlock: '0.2rem',
    paddingInline: '0.6rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: { default: colors.muted, ':hover': colors.text },
    fontFamily: 'inherit',
    fontSize: '0.85rem',
    cursor: 'pointer',
  },
  segmentOn: { backgroundColor: colors.raised, color: colors.text },
  group: { display: 'flex', flexDirection: 'column', gap: 4 },
  heading: {
    margin: 0,
    paddingInline: '0.25rem',
    color: colors.muted,
    fontSize: '0.8rem',
    fontWeight: 500,
  },
  list: { listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 4 },
  row: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) 6.5rem auto',
    alignItems: 'center',
    columnGap: '0.75rem',
    rowGap: '0.25rem',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.line,
    borderRadius: 8,
    paddingBlock: '0.45rem',
    paddingInline: '0.75rem',
    backgroundColor: colors.surface,
  },
  titleWrap: {
    display: 'flex',
    alignItems: 'center',
    gap: '0.45rem',
    minWidth: 0,
  },
  titleLink: {
    minWidth: 0,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    color: colors.text,
    textDecoration: { default: 'none', ':hover': 'underline' },
  },
  streamingDot: {
    width: 6,
    height: 6,
    borderRadius: '50%',
    backgroundColor: colors.accent,
    flexShrink: 0,
    animationName: pulse,
    animationDuration: '1.2s',
    animationIterationCount: 'infinite',
  },
  renameForm: {
    gridColumn: '1 / -1',
    display: 'flex',
    alignItems: 'center',
    gap: '0.5rem',
  },
  renameInput: {
    flex: 1,
    minWidth: 0,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 6,
    outline: 'none',
    paddingBlock: '0.25rem',
    paddingInline: '0.55rem',
    backgroundColor: colors.page,
    color: colors.text,
    fontFamily: 'inherit',
    fontSize: '0.92rem',
  },
  meta: {
    color: colors.muted,
    fontSize: '0.85rem',
    whiteSpace: 'nowrap',
    textAlign: 'right',
  },
  actions: {
    display: 'flex',
    justifyContent: 'flex-end',
    alignItems: 'center',
    gap: '0.4rem',
    color: colors.muted,
    fontSize: '0.85rem',
  },
  button: {
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 8,
    marginBlock: '-0.15rem',
    paddingBlock: '0.2rem',
    paddingInline: '0.65rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: colors.text,
    fontSize: '0.85rem',
    fontFamily: 'inherit',
    cursor: { default: 'pointer', ':disabled': 'default' },
    opacity: { default: 1, ':disabled': 0.4 },
  },
  pinOn: {
    backgroundColor: colors.raised,
    borderColor: colors.lineStrong,
  },
  yes: { color: colors.danger },
  error: { gridColumn: '1 / -1', color: colors.danger, fontSize: '0.85rem' },
});

const DAY = { day: 'numeric', month: 'short', year: 'numeric' } as const;

function formatDate(iso: string | null, withTime = false): string {
  if (iso === null) return 'No messages';
  return new Date(iso).toLocaleString(
    'en-GB',
    withTime ? { ...DAY, hour: '2-digit', minute: '2-digit' } : DAY,
  );
}

type SessionFilter = 'all' | 'pinned';

function SessionRow({
  session,
  rowLabel,
  streaming,
  mode,
  draftTitle,
  busy,
  deleteLocked,
  error,
  onDraftChange,
  onTogglePin,
  onStartRename,
  onSaveRename,
  onCancelRename,
  onStartDelete,
  onConfirmDelete,
  onCancelDelete,
}: {
  session: SessionInfo;
  rowLabel: string;
  streaming: boolean;
  mode: 'idle' | 'editing' | 'confirming' | 'deleting';
  draftTitle: string;
  busy: boolean;
  deleteLocked: boolean;
  error: string | null;
  onDraftChange: (value: string) => void;
  onTogglePin: () => void;
  onStartRename: () => void;
  onSaveRename: () => void;
  onCancelRename: () => void;
  onStartDelete: () => void;
  onConfirmDelete: () => void;
  onCancelDelete: () => void;
}) {
  if (mode === 'editing') {
    return (
      <li aria-label={rowLabel} {...stylex.props(styles.row)}>
        <form
          {...stylex.props(styles.renameForm)}
          onSubmit={(event) => {
            event.preventDefault();
            onSaveRename();
          }}
        >
          <input
            type="text"
            aria-label="Session title"
            value={draftTitle}
            maxLength={MAX_TITLE_LENGTH}
            autoFocus
            disabled={busy}
            onChange={(event) => onDraftChange(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Escape') {
                event.preventDefault();
                onCancelRename();
              }
            }}
            {...stylex.props(styles.renameInput)}
          />
          <button type="submit" disabled={busy} {...stylex.props(styles.button)}>
            {busy ? 'Saving…' : 'Save'}
          </button>
          <button
            type="button"
            disabled={busy}
            {...stylex.props(styles.button)}
            onClick={onCancelRename}
          >
            Cancel
          </button>
        </form>
        {error !== null && <span {...stylex.props(styles.error)}>{error}</span>}
      </li>
    );
  }

  let actions: ReactNode;
  if (mode === 'deleting') {
    actions = 'Deleting…';
  } else if (mode === 'confirming') {
    actions = (
      <>
        Delete?
        <button
          type="button"
          disabled={deleteLocked}
          {...stylex.props(styles.button, styles.yes)}
          onClick={onConfirmDelete}
        >
          Yes
        </button>
        <button type="button" {...stylex.props(styles.button)} onClick={onCancelDelete}>
          No
        </button>
      </>
    );
  } else {
    actions = (
      <>
        <button
          type="button"
          aria-pressed={session.pinned}
          disabled={busy}
          {...stylex.props(styles.button, session.pinned && styles.pinOn)}
          onClick={onTogglePin}
        >
          {session.pinned ? 'Unpin' : 'Pin'}
        </button>
        <button
          type="button"
          disabled={busy}
          {...stylex.props(styles.button)}
          onClick={onStartRename}
        >
          Rename
        </button>
        <button
          type="button"
          disabled={busy || deleteLocked}
          {...stylex.props(styles.button)}
          onClick={onStartDelete}
        >
          Delete
        </button>
      </>
    );
  }

  const activityTooltip = session.last_activity
    ? `Last message: ${formatDate(session.last_activity, true)}`
    : `Created: ${formatDate(session.created_at, true)}`;

  return (
    <li aria-label={rowLabel} {...stylex.props(styles.row)}>
      <div {...stylex.props(styles.titleWrap)}>
        <a href={`#/chat/${session.id}`} title={session.title} {...stylex.props(styles.titleLink)}>
          {session.title}
        </a>
        {streaming && <span aria-label="Streaming" {...stylex.props(styles.streamingDot)} />}
      </div>
      <span {...stylex.props(styles.meta)} title={activityTooltip}>
        {formatDate(session.last_activity)}
      </span>
      <span {...stylex.props(styles.actions)}>{actions}</span>
      {error !== null && <span {...stylex.props(styles.error)}>{error}</span>}
    </li>
  );
}

export function SessionsScreen({
  sessions,
  streamingIds = new Set(),
  onDeleted = () => {},
}: {
  sessions: Loaded<SessionInfo[]>;
  streamingIds?: Set<number>;
  onDeleted?: (sessionId: number) => void;
}) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<SessionFilter>('all');
  const [editingId, setEditingId] = useState<number | null>(null);
  const [draftTitle, setDraftTitle] = useState('');
  const [confirmingId, setConfirmingId] = useState<number | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [busyIds, setBusyIds] = useState<Set<number>>(new Set());
  const [failure, setFailure] = useState<{ id: number; error: string } | null>(null);

  // Sync guards prevent double-submits before React commits the disabled button state.
  const busyRef = useRef<Set<number>>(new Set());
  const deletingRef = useRef<number | null>(null);

  const all = sessions.data ?? [];
  const titleCounts = new Map<string, number>();
  for (const s of all) {
    titleCounts.set(s.title, (titleCounts.get(s.title) ?? 0) + 1);
  }
  const pinnedCount = all.filter((s) => s.pinned).length;
  // Drop back to All once the last pinned session is unpinned so the list never hides behind
  // a filter control that is no longer shown.
  const effectiveFilter: SessionFilter = filter === 'pinned' && pinnedCount > 0 ? 'pinned' : 'all';
  const { pinned, recent } = filterSessions(all, query, effectiveFilter === 'pinned');
  const showHeadings = pinned.length > 0;

  function markBusy(id: number, active: boolean) {
    if (active) busyRef.current.add(id);
    else busyRef.current.delete(id);
    setBusyIds(new Set(busyRef.current));
  }

  function clearErrorFor(id: number) {
    setFailure((prev) => (prev?.id === id ? null : prev));
  }

  async function togglePin(session: SessionInfo) {
    if (busyRef.current.has(session.id) || deletingRef.current === session.id) return;
    clearErrorFor(session.id);
    markBusy(session.id, true);
    try {
      await updateSession(session.id, { pinned: !session.pinned });
      sessions.reload();
    } catch (error) {
      if (error instanceof HttpError && error.status === 404) {
        onDeleted(session.id);
        sessions.reload();
      } else {
        setFailure({
          id: session.id,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    } finally {
      markBusy(session.id, false);
    }
  }

  function startRename(session: SessionInfo) {
    clearErrorFor(session.id);
    if (confirmingId === session.id) setConfirmingId(null);
    setEditingId(session.id);
    setDraftTitle(session.title);
  }

  function cancelRename(id: number) {
    clearErrorFor(id);
    setEditingId((prev) => (prev === id ? null : prev));
  }

  async function saveRename(session: SessionInfo) {
    if (busyRef.current.has(session.id) || deletingRef.current === session.id) return;
    const trimmed = draftTitle.trim();
    if (!trimmed) {
      setFailure({ id: session.id, error: 'Title cannot be empty' });
      return;
    }
    if (trimmed === session.title) {
      cancelRename(session.id);
      return;
    }
    clearErrorFor(session.id);
    markBusy(session.id, true);
    try {
      await updateSession(session.id, { title: trimmed });
      setEditingId((prev) => (prev === session.id ? null : prev));
      sessions.reload();
    } catch (error) {
      if (error instanceof HttpError && error.status === 404) {
        setEditingId((prev) => (prev === session.id ? null : prev));
        onDeleted(session.id);
        sessions.reload();
      } else {
        setFailure({
          id: session.id,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    } finally {
      markBusy(session.id, false);
    }
  }

  function startDelete(id: number) {
    clearErrorFor(id);
    if (editingId === id) setEditingId(null);
    setConfirmingId(id);
  }

  async function remove(id: number) {
    if (deletingRef.current !== null || busyRef.current.has(id)) return;
    clearErrorFor(id);
    deletingRef.current = id;
    setDeletingId(id);
    try {
      await deleteSession(id);
      onDeleted(id);
      sessions.reload();
    } catch (error) {
      if (error instanceof HttpError && error.status === 404) {
        onDeleted(id);
        sessions.reload();
      } else {
        setFailure({
          id,
          error: error instanceof Error ? error.message : String(error),
        });
        sessions.reload();
      }
    } finally {
      deletingRef.current = null;
      setDeletingId(null);
      setConfirmingId((prev) => (prev === id ? null : prev));
    }
  }

  function renderSection(heading: string | null, items: SessionInfo[]) {
    if (items.length === 0) return null;
    return (
      <section key={heading ?? 'all'} {...stylex.props(styles.group)}>
        {heading !== null && (
          <h2 {...stylex.props(styles.heading)}>
            {heading} · {items.length}
          </h2>
        )}
        <ul {...stylex.props(styles.list)}>
          {items.map((session) => {
            const mode =
              deletingId === session.id
                ? 'deleting'
                : editingId === session.id
                  ? 'editing'
                  : confirmingId === session.id
                    ? 'confirming'
                    : 'idle';
            return (
              <SessionRow
                key={session.id}
                session={session}
                rowLabel={
                  (titleCounts.get(session.title) ?? 0) > 1
                    ? `${session.title} (#${session.id})`
                    : session.title
                }
                streaming={streamingIds.has(session.id)}
                mode={mode}
                draftTitle={editingId === session.id ? draftTitle : session.title}
                busy={busyIds.has(session.id)}
                deleteLocked={deletingId !== null}
                error={failure?.id === session.id ? failure.error : null}
                onDraftChange={setDraftTitle}
                onTogglePin={() => void togglePin(session)}
                onStartRename={() => startRename(session)}
                onSaveRename={() => void saveRename(session)}
                onCancelRename={() => cancelRename(session.id)}
                onStartDelete={() => startDelete(session.id)}
                onConfirmDelete={() => void remove(session.id)}
                onCancelDelete={() => setConfirmingId(null)}
              />
            );
          })}
        </ul>
      </section>
    );
  }

  let body: ReactNode;
  if (sessions.data === null) {
    body = (
      <p {...stylex.props(styles.note)}>
        {sessions.error ? `Sessions unavailable: ${sessions.error}` : 'Loading…'}
      </p>
    );
  } else if (all.length === 0) {
    body = <p {...stylex.props(styles.note)}>No sessions yet.</p>;
  } else if (pinned.length === 0 && recent.length === 0) {
    body = <p {...stylex.props(styles.note)}>No sessions match.</p>;
  } else {
    body = (
      <>
        {renderSection(showHeadings ? 'Pinned' : null, pinned)}
        {renderSection(showHeadings ? 'Recent' : null, recent)}
      </>
    );
  }

  return (
    <div {...stylex.props(styles.scroller)}>
      <div {...stylex.props(styles.screen)}>
        <div {...stylex.props(styles.header)}>
          <h1 {...stylex.props(styles.title)}>Sessions</h1>
          <a href="#/" {...stylex.props(styles.newChat)}>
            New chat
          </a>
        </div>
        {all.length > 0 && (
          <div {...stylex.props(styles.toolbar)}>
            <input
              type="search"
              name="query"
              placeholder="Search sessions"
              aria-label="Search sessions"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              {...stylex.props(styles.search)}
            />
            {pinnedCount > 0 && (
              <div role="group" aria-label="Filter" {...stylex.props(styles.choice)}>
                <span {...stylex.props(styles.choiceLabel)}>Show</span>
                <div {...stylex.props(styles.segments)}>
                  {(
                    [
                      { value: 'all', text: 'All' },
                      { value: 'pinned', text: 'Pinned' },
                    ] as const
                  ).map((option) => (
                    <button
                      key={option.value}
                      type="button"
                      aria-pressed={effectiveFilter === option.value}
                      {...stylex.props(
                        styles.segment,
                        effectiveFilter === option.value && styles.segmentOn,
                      )}
                      onClick={() => setFilter(option.value)}
                    >
                      {option.text}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
        {sessions.error !== null && sessions.data !== null && (
          <p {...stylex.props(styles.note)}>Could not refresh sessions: {sessions.error}</p>
        )}
        {body}
      </div>
    </div>
  );
}
