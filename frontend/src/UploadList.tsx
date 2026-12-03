import * as stylex from '@stylexjs/stylex';
import { useRef, type ReactNode } from 'react';
import type { JobInfo } from './api';
import { colors } from './tokens.stylex';
import type { Upload, Uploads } from './uploads';

// The server's SUPPORTED_SUFFIXES (app/services/parser.py), so the picker offers nothing it refuses.
const ACCEPT = '.pdf,.md,.txt,.docx,.xlsx,.pptx';

const STAGES: Record<JobInfo['stage'], string> = {
  queued: 'Queued',
  parsing: 'Reading pages',
  chunking: 'Chunking',
  embedding: 'Embedding',
  done: 'Indexed',
  failed: 'Indexing failed',
};

const styles = stylex.create({
  list: { display: 'flex', flexDirection: 'column', gap: 4 },
  row: {
    display: 'flex',
    alignItems: 'center',
    gap: '0.75rem',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.line,
    borderRadius: 8,
    paddingBlock: '0.45rem',
    paddingInline: '0.75rem',
    backgroundColor: colors.surface,
  },
  compact: { paddingBlock: '0.25rem', fontSize: '0.85rem' },
  name: { flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' },
  type: { color: colors.muted, fontSize: '0.75rem', textTransform: 'uppercase' },
  status: { color: colors.muted, whiteSpace: 'nowrap' },
  failed: { color: colors.danger },
  button: {
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 8,
    paddingBlock: '0.2rem',
    paddingInline: '0.7rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: colors.text,
    fontSize: '0.85rem',
    fontFamily: 'inherit',
    cursor: 'pointer',
  },
  // Negative block margins keep a button from making its row taller than a row of plain text.
  inRow: { marginBlock: '-0.15rem' },
  round: {
    width: '1.6rem',
    height: '1.6rem',
    marginBlock: '-0.3rem',
    paddingInline: 0,
    borderRadius: '50%',
    lineHeight: 1,
  },
  plain: {
    borderStyle: 'none',
    backgroundColor: 'transparent',
    color: { default: colors.muted, ':hover': colors.text },
    fontSize: '1.1rem',
    lineHeight: 1,
    cursor: 'pointer',
  },
  hidden: { display: 'none' },
});

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`;

function fileType(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot > 0 ? name.slice(dot + 1) : '';
}

function statusText(upload: Upload): string {
  const { phase, job } = upload;
  if (phase === 'sending') return 'Uploading…';
  if (phase === 'indexing') return job ? `${STAGES[job.stage]} · ${job.progress}%` : STAGES.queued;
  if (phase === 'done' && job) {
    const unreadable = job.failed_pages
      ? ` · ${job.failed_pages} of ${plural(job.pages, 'page')} unreadable`
      : '';
    return `Indexed · ${plural(job.chunks, 'chunk')}${unreadable}`;
  }
  return '';
}

function Row({ upload, uploads, compact }: { upload: Upload; uploads: Uploads; compact: boolean }) {
  const { phase } = upload;
  const dismiss = (
    <button
      type="button"
      aria-label={`Remove ${upload.file.name} from this list`}
      {...stylex.props(styles.plain)}
      onClick={() => uploads.dismiss(upload.key)}
    >
      ×
    </button>
  );

  let actions: ReactNode;
  if (phase === 'selected') {
    actions = (
      <>
        <button
          type="button"
          {...stylex.props(styles.button, styles.inRow)}
          onClick={() => uploads.index(upload)}
        >
          Index
        </button>
        {dismiss}
      </>
    );
  } else if (phase === 'failed') {
    actions = (
      <>
        <span {...stylex.props(styles.failed)} title={upload.error ?? undefined}>
          {upload.jobId ? 'Connection lost' : 'Indexing failed'}
        </span>
        <button
          type="button"
          aria-label="Retry indexing"
          title="Retry"
          {...stylex.props(styles.button, styles.round)}
          onClick={() => uploads.index(upload)}
        >
          ↻
        </button>
        {dismiss}
      </>
    );
  } else {
    actions = (
      <>
        <span {...stylex.props(styles.status)}>{statusText(upload)}</span>
        {phase === 'done' && dismiss}
      </>
    );
  }

  return (
    <div {...stylex.props(styles.row, compact && styles.compact)}>
      <span {...stylex.props(styles.name)} title={upload.file.name}>
        {upload.file.name}
      </span>
      <span {...stylex.props(styles.type)}>{fileType(upload.file.name)}</span>
      {actions}
    </div>
  );
}

export function UploadList({ uploads, compact = false }: { uploads: Uploads; compact?: boolean }) {
  if (uploads.uploads.length === 0) return null;
  return (
    <div {...stylex.props(styles.list)}>
      {uploads.uploads.map((upload) => (
        <Row key={upload.key} upload={upload} uploads={uploads} compact={compact} />
      ))}
    </div>
  );
}

/** A button that opens the file dialog; the chosen files become rows waiting for Index. */
export function UploadPicker({ uploads, label, title, style }: {
  uploads: Uploads;
  label: ReactNode;
  /** Names a button whose label is only a symbol. */
  title?: string;
  style?: stylex.StyleXStyles;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <button
        type="button"
        title={title}
        aria-label={title}
        {...stylex.props(styles.button, style)}
        onClick={() => input.current?.click()}
      >
        {label}
      </button>
      <input
        ref={input}
        type="file"
        multiple
        accept={ACCEPT}
        {...stylex.props(styles.hidden)}
        onChange={(change) => {
          if (change.target.files) uploads.add(change.target.files);
          // Cleared so that choosing the same file again still fires a change.
          change.target.value = '';
        }}
      />
    </>
  );
}
