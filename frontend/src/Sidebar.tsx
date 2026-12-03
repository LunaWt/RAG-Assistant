import * as stylex from '@stylexjs/stylex';
import { useState, type PointerEvent, type ReactNode } from 'react';
import type { FileInfo, Loaded, SessionInfo } from './api';
import { sidebarFiles, sidebarSessions } from './lists';
import { filesHref, type Route } from './route';
import { colors } from './tokens.stylex';

// Current 16rem (272px at 17px root) is 75% of the resizable range -> 50%..100% = 181..363px.
const SIDEBAR_MIN = 181;
const SIDEBAR_DEFAULT = 272;
const SIDEBAR_MAX = 363;

const pulse = stylex.keyframes({
  '0%': { opacity: 0.35 },
  '50%': { opacity: 1 },
  '100%': { opacity: 0.35 },
});

const styles = stylex.create({
  shell: {
    position: 'relative',
    display: 'flex',
    flexShrink: 0,
    height: '100%',
  },
  bar: {
    boxSizing: 'border-box',
    width: '100%',
    height: '100%',
    overflowY: 'auto',
    display: 'flex',
    flexDirection: 'column',
    gap: '1.25rem',
    paddingBlock: '1rem',
    paddingInline: '0.6rem',
    borderRightWidth: 1,
    borderRightStyle: 'solid',
    borderRightColor: colors.line,
    fontSize: '0.92rem',
  },
  rail: {
    boxSizing: 'border-box',
    width: '3rem',
    flexShrink: 0,
    height: '100%',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    paddingTop: '0.85rem',
    borderRightWidth: 1,
    borderRightStyle: 'solid',
    borderRightColor: colors.line,
  },
  brandRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: '0.4rem',
    paddingInline: '0.6rem 0.25rem',
  },
  brand: {
    fontWeight: 600,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  toggleBtn: {
    display: 'inline-flex',
    alignItems: 'center',
    justifyContent: 'center',
    width: '1.85rem',
    height: '1.85rem',
    flexShrink: 0,
    borderStyle: 'none',
    borderRadius: 6,
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: { default: colors.muted, ':hover': colors.text },
    cursor: 'pointer',
  },
  handle: {
    position: 'absolute',
    top: 0,
    right: -3,
    bottom: 0,
    width: 6,
    cursor: 'col-resize',
    zIndex: 5,
    backgroundColor: { default: 'transparent', ':hover': colors.lineStrong },
  },
  handleActive: {
    backgroundColor: colors.lineStrong,
  },
  group: { display: 'flex', flexDirection: 'column', gap: 2 },
  heading: {
    paddingInline: '0.6rem',
    paddingBottom: '0.3rem',
    color: colors.muted,
    fontSize: '0.8rem',
  },
  // One line per item: a long name is cut with an ellipsis at the column's edge.
  item: {
    display: 'flex',
    alignItems: 'baseline',
    gap: '0.5rem',
    borderRadius: 8,
    paddingBlock: '0.35rem',
    paddingInline: '0.6rem',
    textDecoration: 'none',
    color: colors.text,
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
  },
  active: { backgroundColor: colors.raised },
  label: { flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' },
  type: { color: colors.muted, fontSize: '0.75rem', textTransform: 'uppercase' },
  streamingDot: {
    width: 6,
    height: 6,
    borderRadius: '50%',
    backgroundColor: colors.accent,
    flexShrink: 0,
    alignSelf: 'center',
    animationName: pulse,
    animationDuration: '1.2s',
    animationIterationCount: 'infinite',
  },
  note: { paddingInline: '0.6rem', color: colors.muted, fontSize: '0.85rem' },
});

function Item({ href, active, title, children }: {
  href: string;
  active: boolean;
  title?: string;
  children: ReactNode;
}) {
  return (
    <a
      href={href}
      title={title}
      aria-current={active ? 'page' : undefined}
      {...stylex.props(styles.item, active && styles.active)}
    >
      {children}
    </a>
  );
}

function SessionGroup({ heading, sessions, route, streamingIds }: {
  heading: string;
  sessions: SessionInfo[];
  route: Route;
  streamingIds: Set<number>;
}) {
  if (sessions.length === 0) return null;
  return (
    <div {...stylex.props(styles.group)}>
      <div {...stylex.props(styles.heading)}>{heading}</div>
      {sessions.map((session) => (
        <Item
          key={session.id}
          href={`#/chat/${session.id}`}
          title={session.title}
          active={route.screen === 'chat' && route.sessionId === session.id}
        >
          <span {...stylex.props(styles.label)}>{session.title}</span>
          {streamingIds.has(session.id) && (
            <span aria-label="Streaming" {...stylex.props(styles.streamingDot)} />
          )}
        </Item>
      ))}
    </div>
  );
}

function SidebarIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4">
      <rect x="1.75" y="2.25" width="12.5" height="11.5" rx="2" />
      <line x1="6" y1="2.25" x2="6" y2="13.75" />
    </svg>
  );
}

export function Sidebar({ route, sessions, files, streamingIds = new Set() }: {
  route: Route;
  sessions: Loaded<SessionInfo[]>;
  files: Loaded<FileInfo[]>;
  streamingIds?: Set<number>;
}) {
  const [open, setOpen] = useState(true);
  const [width, setWidth] = useState(SIDEBAR_DEFAULT);
  const [resizing, setResizing] = useState(false);

  const { pinned, recent } = sidebarSessions(sessions.data ?? []);
  const newest = sidebarFiles(files.data ?? []);

  function startResize(event: PointerEvent<HTMLDivElement>) {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setResizing(true);
  }

  function moveResize(event: PointerEvent<HTMLDivElement>) {
    if (!resizing) return;
    const clamped = Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, Math.round(event.clientX)));
    setWidth(clamped);
  }

  function endResize(event: PointerEvent<HTMLDivElement>) {
    if (!resizing) return;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setResizing(false);
  }

  if (!open) {
    return (
      <div {...stylex.props(styles.rail)}>
        <button
          type="button"
          aria-label="Show sidebar"
          title="Show sidebar"
          {...stylex.props(styles.toggleBtn)}
          onClick={() => setOpen(true)}
        >
          <SidebarIcon />
        </button>
      </div>
    );
  }

  return (
    <div {...stylex.props(styles.shell)} style={{ width }}>
      <nav {...stylex.props(styles.bar)}>
        <div {...stylex.props(styles.brandRow)}>
          <div {...stylex.props(styles.brand)}>RAG Agent</div>
          <button
            type="button"
            aria-label="Hide sidebar"
            title="Hide sidebar"
            {...stylex.props(styles.toggleBtn)}
            onClick={() => setOpen(false)}
          >
            <SidebarIcon />
          </button>
        </div>

        <div {...stylex.props(styles.group)}>
          <Item href="#/" active={route.screen === 'chat' && route.sessionId === null}>
            <span {...stylex.props(styles.label)}>New chat</span>
          </Item>
          <Item href="#/sessions" active={route.screen === 'sessions'}>
            <span {...stylex.props(styles.label)}>Sessions</span>
          </Item>
          <Item href="#/files" active={route.screen === 'files'}>
            <span {...stylex.props(styles.label)}>Files</span>
          </Item>
        </div>

        {sessions.error && !sessions.data ? (
          <div {...stylex.props(styles.note)}>Sessions unavailable</div>
        ) : (
          <>
            <SessionGroup heading="Pinned" sessions={pinned} route={route} streamingIds={streamingIds} />
            <SessionGroup heading="Recents" sessions={recent} route={route} streamingIds={streamingIds} />
          </>
        )}

        {files.error && !files.data ? (
          <div {...stylex.props(styles.note)}>Files unavailable</div>
        ) : (
          newest.length > 0 && (
            <div {...stylex.props(styles.group)}>
              <div {...stylex.props(styles.heading)}>Recent files</div>
              {newest.map((file) => (
                <Item
                  key={file.name}
                  href={filesHref(file.name)}
                  title={file.name}
                  active={route.screen === 'files' && route.file === file.name}
                >
                  <span {...stylex.props(styles.label)}>{file.name}</span>
                  <span {...stylex.props(styles.type)}>{file.type}</span>
                </Item>
              ))}
            </div>
          )
        )}
      </nav>
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize sidebar"
        aria-valuemin={SIDEBAR_MIN}
        aria-valuemax={SIDEBAR_MAX}
        aria-valuenow={width}
        {...stylex.props(styles.handle, resizing && styles.handleActive)}
        onPointerDown={startResize}
        onPointerMove={moveResize}
        onPointerUp={endResize}
        onPointerCancel={endResize}
      />
    </div>
  );
}
