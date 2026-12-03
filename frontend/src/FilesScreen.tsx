import * as stylex from '@stylexjs/stylex';
import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react';
import { deleteFile, HttpError, type FileInfo, type Loaded } from './api';
import { FilePreview } from './FilePreview';
import {
  filterAndSortFiles,
  groupFiles,
  presentTypes,
  type FileGroupBy,
  type FileSort,
} from './lists';
import { colors } from './tokens.stylex';
import { UploadList, UploadPicker } from './UploadList';
import type { Uploads } from './uploads';

const PREVIEW_MIN = 0.2;
const PREVIEW_DEFAULT = 0.48;
const PREVIEW_MAX = 0.8;

const styles = stylex.create({
  split: {
    display: 'flex',
    height: '100%',
    width: '100%',
    overflow: 'hidden',
  },
  splitResizing: {
    userSelect: 'none',
    cursor: 'col-resize',
  },
  listPane: {
    flex: 1,
    minWidth: 0,
    height: '100%',
    overflowY: 'auto',
    '::-webkit-scrollbar': { width: 8 },
    '::-webkit-scrollbar-thumb': { backgroundColor: colors.lineStrong, borderRadius: 4 },
  },
  splitHandle: {
    width: 6,
    marginInline: -3,
    flexShrink: 0,
    cursor: 'col-resize',
    zIndex: 5,
    backgroundColor: { default: 'transparent', ':hover': colors.lineStrong },
  },
  splitHandleActive: {
    backgroundColor: colors.lineStrong,
  },
  previewPane: {
    flexGrow: 0,
    flexShrink: 0,
    minWidth: 0,
    height: '100%',
  },
  previewPaneResizing: {
    pointerEvents: 'none',
  },
  missingPanel: {
    boxSizing: 'border-box',
    height: '100%',
    padding: '1.25rem',
    backgroundColor: colors.surface,
    borderLeftWidth: 1,
    borderLeftStyle: 'solid',
    borderLeftColor: colors.line,
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: '0.75rem',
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
  screenSplit: {
    maxWidth: 'none',
  },
  header: { display: 'flex', alignItems: 'center', justifyContent: 'space-between' },
  title: { margin: 0, fontSize: '1.4rem', fontWeight: 500 },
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
  // A segmented control: the chosen option is a filled segment inside one rounded frame.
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
  heading: { margin: 0, paddingInline: '0.25rem', color: colors.muted, fontSize: '0.8rem', fontWeight: 500 },
  list: { listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 4 },
  // Fixed columns after the name, so size and date line up from row to row; the last one fits
  // "Preview Delete" and "Delete? Yes No". When the preview pane is open, size and date hide so
  // the file name keeps room to stay readable.
  row: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) 2.5rem 4rem 6rem 11rem',
    alignItems: 'center',
    columnGap: '0.75rem',
    rowGap: '0.2rem',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.line,
    borderRadius: 8,
    paddingBlock: '0.45rem',
    paddingInline: '0.75rem',
    backgroundColor: colors.surface,
  },
  rowCompact: {
    gridTemplateColumns: 'minmax(0, 1fr) 2.5rem 11rem',
  },
  rowSelected: {
    borderColor: colors.lineStrong,
    backgroundColor: colors.raised,
  },
  nameButton: {
    borderStyle: 'none',
    padding: 0,
    backgroundColor: 'transparent',
    color: colors.text,
    fontSize: 'inherit',
    fontFamily: 'inherit',
    textAlign: 'left',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    cursor: 'pointer',
    textDecoration: { default: 'none', ':hover': 'underline' },
  },
  type: { color: colors.muted, fontSize: '0.75rem', textTransform: 'uppercase' },
  meta: { color: colors.muted, fontSize: '0.85rem', whiteSpace: 'nowrap', textAlign: 'right' },
  actions: {
    display: 'flex',
    justifyContent: 'flex-end',
    alignItems: 'center',
    gap: '0.4rem',
    color: colors.muted,
    fontSize: '0.85rem',
  },
  error: { gridColumn: '1 / -1', color: colors.danger, fontSize: '0.85rem' },
  button: {
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 8,
    // Negative block margins keep a button from making its row taller than a row of plain text.
    marginBlock: '-0.15rem',
    paddingBlock: '0.2rem',
    paddingInline: '0.7rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: colors.text,
    fontSize: '0.85rem',
    fontFamily: 'inherit',
    cursor: { default: 'pointer', ':disabled': 'default' },
    opacity: { default: 1, ':disabled': 0.4 },
  },
  yes: { color: colors.danger },
});

const UNITS = ['B', 'KB', 'MB', 'GB'];

function formatSize(bytes: number | null): string {
  if (bytes === null) return '—';
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < UNITS.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return unit === 0 ? `${value} B` : `${value.toFixed(1)} ${UNITS[unit]}`;
}

const DAY = { day: 'numeric', month: 'short', year: 'numeric' } as const;

/** The day in the row, with the time in its tooltip. */
const formatDate = (iso: string | null, withTime = false) =>
  iso === null
    ? '—'
    : new Date(iso).toLocaleString('en-GB', withTime ? { ...DAY, hour: '2-digit', minute: '2-digit' } : DAY);

/** One labelled row of mutually exclusive options. */
function Choice<T extends string | null>({ label, value, options, onChange }: {
  label: string;
  value: T;
  options: { value: T; text: string }[];
  onChange: (value: T) => void;
}) {
  return (
    <div role="group" aria-label={label} {...stylex.props(styles.choice)}>
      <span {...stylex.props(styles.choiceLabel)}>{label}</span>
      <div {...stylex.props(styles.segments)}>
        {options.map((option) => (
          <button
            key={option.text}
            type="button"
            aria-pressed={option.value === value}
            {...stylex.props(styles.segment, option.value === value && styles.segmentOn)}
            onClick={() => onChange(option.value)}
          >
            {option.text}
          </button>
        ))}
      </div>
    </div>
  );
}

function FileRow({
  file,
  state,
  locked,
  selected,
  compact,
  error,
  onPreview,
  onDelete,
  onYes,
  onNo,
}: {
  file: FileInfo;
  state: 'idle' | 'confirming' | 'deleting';
  /** Some delete is in flight: the screen follows one at a time. */
  locked: boolean;
  selected: boolean;
  compact: boolean;
  error: string | null;
  onPreview: () => void;
  onDelete: () => void;
  onYes: () => void;
  onNo: () => void;
}) {
  let actions: ReactNode;
  if (state === 'deleting') {
    actions = 'Deleting…';
  } else if (state === 'confirming') {
    actions = (
      <>
        Delete?
        <button type="button" {...stylex.props(styles.button, styles.yes)} onClick={onYes}>
          Yes
        </button>
        <button type="button" {...stylex.props(styles.button)} onClick={onNo}>
          No
        </button>
      </>
    );
  } else {
    actions = (
      <>
        <button
          type="button"
          aria-pressed={selected}
          {...stylex.props(styles.button)}
          onClick={onPreview}
        >
          Preview
        </button>
        <button type="button" disabled={locked} {...stylex.props(styles.button)} onClick={onDelete}>
          Delete
        </button>
      </>
    );
  }

  return (
    <li
      aria-label={file.name}
      {...stylex.props(styles.row, compact && styles.rowCompact, selected && styles.rowSelected)}
    >
      <button
        type="button"
        {...stylex.props(styles.nameButton)}
        title={file.name}
        onClick={onPreview}
      >
        {file.name}
      </button>
      <span {...stylex.props(styles.type)}>{file.type}</span>
      {!compact && <span {...stylex.props(styles.meta)}>{formatSize(file.size)}</span>}
      {!compact && (
        <span {...stylex.props(styles.meta)} title={formatDate(file.uploaded_at, true)}>
          {formatDate(file.uploaded_at)}
        </span>
      )}
      <span {...stylex.props(styles.actions)}>{actions}</span>
      {error !== null && <span {...stylex.props(styles.error)}>{error}</span>}
    </li>
  );
}

export function FilesScreen({
  files,
  uploads,
  selectedFile = null,
  filePage = 1,
  onSelectFile = () => {},
}: {
  files: Loaded<FileInfo[]>;
  uploads: Uploads;
  selectedFile?: string | null;
  filePage?: number;
  onSelectFile?: (name: string | null, page?: number) => void;
}) {
  // Only what the user sets lives in state; the visible list is computed from it on each render.
  const [query, setQuery] = useState('');
  const [typeFilter, setTypeFilter] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<FileSort>('date');
  const [groupBy, setGroupBy] = useState<FileGroupBy>('none');
  // The two-step delete: the row showing Yes / No, the file whose DELETE is in flight, and the
  // last delete that failed.
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [failure, setFailure] = useState<{ name: string; error: string } | null>(null);
  const [previewRatio, setPreviewRatio] = useState(PREVIEW_DEFAULT);
  const [resizing, setResizing] = useState(false);
  const splitRef = useRef<HTMLDivElement>(null);

  const selectedRef = useRef(selectedFile);
  useEffect(() => {
    selectedRef.current = selectedFile;
  }, [selectedFile]);

  function startResize(event: PointerEvent<HTMLDivElement>) {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setResizing(true);
  }

  function moveResize(event: PointerEvent<HTMLDivElement>) {
    if (!resizing || !splitRef.current) return;
    const rect = splitRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const raw = (rect.right - event.clientX) / rect.width;
    setPreviewRatio(Math.min(PREVIEW_MAX, Math.max(PREVIEW_MIN, raw)));
  }

  function endResize(event: PointerEvent<HTMLDivElement>) {
    if (!resizing) return;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setResizing(false);
  }

  const all = files.data ?? [];
  const types = presentTypes(all);
  // Once the last file of the chosen type is deleted, its option disappears; a filter left on
  // it would hide every other file behind a choice the screen no longer shows.
  const type = typeFilter !== null && types.includes(typeFilter) ? typeFilter : null;
  const groups = groupFiles(filterAndSortFiles(all, { query, type, sortBy }), groupBy);
  const previewFile = selectedFile !== null ? (all.find((f) => f.name === selectedFile) ?? null) : null;
  const splitOpen = selectedFile !== null && (previewFile !== null || files.data !== null);

  const deletingRef = useRef<string | null>(null);

  /** Yes on a row. A 404 means the file is already gone (another tab, an earlier request). */
  async function remove(name: string): Promise<void> {
    if (deletingRef.current !== null) return;
    deletingRef.current = name;
    setFailure(null)
    try {
      setDeleting(name)
      await deleteFile(name)
      if (selectedRef.current === name) onSelectFile(null)
      files.reload()
      
    }
    catch (error) {
      if (error instanceof HttpError && error.status === 404) {
        if (selectedRef.current === name) onSelectFile(null)
        files.reload()
      }
      else {
        setFailure({name: name, error: error instanceof Error ? error.message : String(error)})
        files.reload()
      }
    }
    finally {
      deletingRef.current = null;
      setDeleting(null)
      setConfirming(null)
    }
  }

  let list: ReactNode;
  if (files.data === null) {
    list = (
      <p {...stylex.props(styles.note)}>
        {files.error ? `Files unavailable: ${files.error}` : 'Loading…'}
      </p>
    );
  } else if (all.length === 0) {
    list = <p {...stylex.props(styles.note)}>No indexed files yet.</p>;
  } else if (groups.length === 0) {
    list = <p {...stylex.props(styles.note)}>No files match.</p>;
  } else {
    list = groups.map((group) => (
      <section key={group.heading ?? 'all'} {...stylex.props(styles.group)}>
        {group.heading !== null && (
          <h2 {...stylex.props(styles.heading)}>
            {group.heading} · {group.files.length}
          </h2>
        )}
        <ul {...stylex.props(styles.list)}>
          {group.files.map((file) => (
            <FileRow
              key={file.name}
              file={file}
              state={
                deleting === file.name
                  ? 'deleting'
                  : confirming === file.name
                    ? 'confirming'
                    : 'idle'
              }
              locked={deleting !== null}
              selected={selectedFile === file.name}
              compact={splitOpen}
              error={failure?.name === file.name ? failure.error : null}
              onPreview={() => onSelectFile(selectedFile === file.name ? null : file.name)}
              onDelete={() => setConfirming(file.name)}
              onYes={() => void remove(file.name)}
              onNo={() => setConfirming(null)}
            />
          ))}
        </ul>
      </section>
    ));
  }

  return (
    <div ref={splitRef} {...stylex.props(styles.split, resizing && styles.splitResizing)}>
      <div {...stylex.props(styles.listPane)}>
        <div {...stylex.props(styles.screen, splitOpen && styles.screenSplit)}>
          <div {...stylex.props(styles.header)}>
            <h1 {...stylex.props(styles.title)}>Files</h1>
            <UploadPicker uploads={uploads} label="Upload files" />
          </div>
          <UploadList uploads={uploads} />
          {all.length > 0 && (
            <div {...stylex.props(styles.toolbar)}>
              <input
                type="search"
                name="query"
                placeholder="Search files"
                aria-label="Search files"
                value={query}
                onChange={(change) => setQuery(change.target.value)}
                {...stylex.props(styles.search)}
              />
              <Choice
                label="Sort"
                value={sortBy}
                onChange={setSortBy}
                options={[
                  { value: 'date', text: 'Newest' },
                  { value: 'size', text: 'Largest' },
                ]}
              />
              <Choice
                label="Group"
                value={groupBy}
                onChange={setGroupBy}
                options={[
                  { value: 'none', text: 'None' },
                  { value: 'type', text: 'Type' },
                  { value: 'date', text: 'Date' },
                ]}
              />
              {types.length > 1 && (
                <Choice
                  label="Type"
                  value={type}
                  onChange={setTypeFilter}
                  options={[
                    { value: null, text: 'All' },
                    ...types.map((t) => ({ value: t, text: t.toUpperCase() })),
                  ]}
                />
              )}
            </div>
          )}
          {files.error !== null && files.data !== null && (
            <p {...stylex.props(styles.note)}>Could not refresh the list: {files.error}</p>
          )}
          {list}
        </div>
      </div>
      {splitOpen && (
        <>
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize preview panel"
            aria-valuemin={Math.round(PREVIEW_MIN * 100)}
            aria-valuemax={Math.round(PREVIEW_MAX * 100)}
            aria-valuenow={Math.round(previewRatio * 100)}
            {...stylex.props(styles.splitHandle, resizing && styles.splitHandleActive)}
            onPointerDown={startResize}
            onPointerMove={moveResize}
            onPointerUp={endResize}
            onPointerCancel={endResize}
          />
          <div
            {...stylex.props(styles.previewPane, resizing && styles.previewPaneResizing)}
            style={{ flexBasis: `${previewRatio * 100}%` }}
          >
            {previewFile ? (
              <FilePreview
                key={`${previewFile.name}:${previewFile.uploaded_at ?? ''}:${previewFile.size ?? ''}`}
                file={previewFile}
                page={filePage}
                onPageChange={(nextPage) => onSelectFile(previewFile.name, nextPage)}
                onClose={() => onSelectFile(null)}
              />
            ) : (
              <aside aria-label="Missing file preview" {...stylex.props(styles.missingPanel)}>
                <p {...stylex.props(styles.note)}>
                  File “{selectedFile}” is not in the index.
                </p>
                <button type="button" {...stylex.props(styles.button)} onClick={() => onSelectFile(null)}>
                  Close
                </button>
              </aside>
            )}
          </div>
        </>
      )}
    </div>
  );
}
