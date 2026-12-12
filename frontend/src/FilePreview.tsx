import * as stylex from '@stylexjs/stylex';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import Markdown from 'react-markdown';
import {
  documentFileUrl,
  getDocumentChunks,
  getDocumentTextPage,
  type DocumentChunk,
  type DocumentTextPage,
  type FileInfo,
} from './api';
import type { ShikiToken } from './shikiHighlight';
import { colors } from './tokens.stylex';

const CHUNK_PAGE_SIZE = 20;

export type PreviewMode = 'file' | 'preview' | 'source' | 'chunks';

const MODE_LABELS: Record<PreviewMode, string> = {
  file: 'File',
  preview: 'Preview',
  source: 'Source',
  chunks: 'Chunks',
};

function availableModes(file: FileInfo): PreviewMode[] {
  if (file.size === null) return ['chunks'];
  if (file.type === 'md') return ['preview', 'source', 'chunks'];
  if (file.type === 'pdf' || file.type === 'txt') return ['file', 'chunks'];
  return ['chunks'];
}

function formatPages(pages: number[]): string | null {
  if (pages.length === 0) return null;
  if (pages.length === 1) return `p. ${pages[0]}`;
  const sorted = [...pages].sort((a, b) => a - b);
  const contiguous = sorted[sorted.length - 1] - sorted[0] === sorted.length - 1;
  return contiguous ? `pp. ${sorted[0]}–${sorted[sorted.length - 1]}` : `pp. ${sorted.join(', ')}`;
}

const isAbortError = (error: unknown) =>
  typeof error === 'object' && error !== null && 'name' in error && error.name === 'AbortError';

const styles = stylex.create({
  panel: {
    display: 'flex',
    flexDirection: 'column',
    height: '100%',
    minWidth: 0,
    backgroundColor: colors.surface,
    borderLeftWidth: 1,
    borderLeftStyle: 'solid',
    borderLeftColor: colors.line,
  },
  header: {
    display: 'flex',
    flexDirection: 'column',
    gap: '0.6rem',
    paddingBlock: '0.85rem',
    paddingInline: '1rem',
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: colors.line,
    flexShrink: 0,
  },
  topRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: '0.5rem',
  },
  title: {
    margin: 0,
    fontSize: '0.98rem',
    fontWeight: 500,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    minWidth: 0,
  },
  controls: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: '0.5rem',
  },
  segments: {
    display: 'flex',
    gap: 2,
    padding: 2,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.line,
    borderRadius: 8,
    backgroundColor: colors.page,
  },
  segment: {
    borderStyle: 'none',
    borderRadius: 6,
    paddingBlock: '0.2rem',
    paddingInline: '0.6rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: { default: colors.muted, ':hover': colors.text },
    fontFamily: 'inherit',
    fontSize: '0.82rem',
    cursor: 'pointer',
  },
  segmentOn: { backgroundColor: colors.raised, color: colors.text },
  headerActions: {
    display: 'flex',
    alignItems: 'center',
    gap: '0.4rem',
    flexShrink: 0,
  },
  linkButton: {
    display: 'inline-block',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 8,
    paddingBlock: '0.2rem',
    paddingInline: '0.6rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: colors.text,
    fontSize: '0.82rem',
    textDecoration: 'none',
    cursor: 'pointer',
  },
  close: {
    borderStyle: 'none',
    borderRadius: 6,
    width: '1.75rem',
    height: '1.75rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: { default: colors.muted, ':hover': colors.text },
    fontSize: '1.15rem',
    lineHeight: 1,
    cursor: 'pointer',
    flexShrink: 0,
  },
  body: {
    flex: 1,
    minHeight: 0,
    overflow: 'auto',
    padding: '1rem',
    '::-webkit-scrollbar': { width: 8, height: 8 },
    '::-webkit-scrollbar-thumb': { backgroundColor: colors.lineStrong, borderRadius: 4 },
  },
  pdfWrap: {
    flex: 1,
    minHeight: 0,
    display: 'flex',
  },
  iframe: {
    width: '100%',
    height: '100%',
    borderStyle: 'none',
    backgroundColor: colors.page,
  },
  pre: {
    margin: 0,
    fontFamily: 'ui-monospace, "Cascadia Mono", Consolas, monospace',
    fontSize: '0.84rem',
    lineHeight: 1.55,
    whiteSpace: 'pre',
  },
  preWrap: {
    whiteSpace: 'pre-wrap',
    overflowWrap: 'anywhere',
  },
  pager: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: '0.5rem',
    paddingBlock: '0.5rem',
    paddingInline: '1rem',
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: colors.line,
    backgroundColor: colors.page,
    fontSize: '0.82rem',
    color: colors.muted,
    flexShrink: 0,
  },
  pagerButtons: {
    display: 'flex',
    alignItems: 'center',
    gap: '0.4rem',
  },
  toggleOn: {
    backgroundColor: colors.raised,
    borderColor: colors.lineStrong,
  },
  linkButtonDisabled: {
    cursor: { default: 'pointer', ':disabled': 'default' },
    opacity: { default: 1, ':disabled': 0.45 },
  },
  proseBox: {
    fontSize: '0.94rem',
    lineHeight: 1.6,
  },
  note: {
    margin: 0,
    color: colors.muted,
    fontSize: '0.88rem',
  },
  errorBox: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: '0.6rem',
  },
  errorText: {
    margin: 0,
    color: colors.danger,
    fontSize: '0.88rem',
  },
  chunksWrap: {
    display: 'flex',
    flexDirection: 'column',
    gap: '0.75rem',
  },
  chunksMeta: {
    margin: 0,
    color: colors.muted,
    fontSize: '0.82rem',
  },
  chunkCard: {
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.line,
    borderRadius: 8,
    backgroundColor: colors.page,
    paddingBlock: '0.65rem',
    paddingInline: '0.8rem',
    display: 'flex',
    flexDirection: 'column',
    gap: '0.4rem',
  },
  chunkHead: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: '0.5rem',
    color: colors.muted,
    fontSize: '0.78rem',
  },
  chunkText: {
    margin: 0,
    fontSize: '0.86rem',
    lineHeight: 1.5,
    whiteSpace: 'pre-wrap',
    overflowWrap: 'anywhere',
  },
  loadMore: {
    alignSelf: 'center',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colors.lineStrong,
    borderRadius: 8,
    paddingBlock: '0.35rem',
    paddingInline: '0.9rem',
    backgroundColor: { default: 'transparent', ':hover': colors.raised },
    color: colors.text,
    fontSize: '0.85rem',
    cursor: { default: 'pointer', ':disabled': 'default' },
    opacity: { default: 1, ':disabled': 0.5 },
  },
});

function MarkdownSource({ text, wrap }: { text: string; wrap: boolean }) {
  const [highlighted, setHighlighted] = useState<{ text: string; lines: ShikiToken[][] } | null>(null);

  useEffect(() => {
    let active = true;
    // Keep the grammar bundle out of chat and ordinary previews. Show plain text
    // while it loads, and skip highlighting a page the user has left.
    void import('./shikiHighlight')
      .then(async ({ highlightMarkdownShiki }) => {
        if (!active) return;
        const lines = await highlightMarkdownShiki(text);
        if (active) setHighlighted({ text, lines });
      })
      .catch(() => {
        // Fall back to plain uncolored text if Shiki fails to initialize.
      });
    return () => {
      active = false;
    };
  }, [text]);

  if (!highlighted || highlighted.text !== text) {
    return <pre {...stylex.props(styles.pre, wrap && styles.preWrap)}>{text}</pre>;
  }

  return (
    <pre {...stylex.props(styles.pre, wrap && styles.preWrap)}>
      {highlighted.lines.map((tokens, lineIdx) => (
        <span key={lineIdx}>
          {tokens.map((token, tokIdx) => (
            <span
              key={tokIdx}
              style={{
                color: token.color,
                fontStyle: token.fontStyle && token.fontStyle & 1 ? 'italic' : undefined,
                fontWeight: token.fontStyle && token.fontStyle & 2 ? 600 : undefined,
                textDecoration: token.fontStyle && token.fontStyle & 4 ? 'underline' : undefined,
              }}
            >
              {token.content}
            </span>
          ))}
          {lineIdx < highlighted.lines.length - 1 ? '\n' : null}
        </span>
      ))}
    </pre>
  );
}

export function FilePreview({
  file,
  page = 1,
  onPageChange = () => {},
  onClose,
}: {
  file: FileInfo;
  page?: number;
  onPageChange?: (page: number) => void;
  onClose: () => void;
}) {
  const modes = availableModes(file);
  const [mode, setMode] = useState<PreviewMode>(modes[0]);
  const [wrapLines, setWrapLines] = useState(true);
  const hasOriginal = file.size !== null;
  const needsTextFetch = hasOriginal && (file.type === 'md' || file.type === 'txt');

  // Paginated text content state: only the current <=100 KB page stays in memory.
  const [loadedText, setLoadedText] = useState<{ page: number; data: DocumentTextPage } | null>(null);
  const [textFailure, setTextFailure] = useState<{ page: number; message: string } | null>(null);
  const [textAttempt, setTextAttempt] = useState(0);

  const textPage = loadedText?.page === page ? loadedText.data : null;
  const textError = textFailure?.page === page ? textFailure.message : null;
  const textLoading = needsTextFetch && textPage === null && textError === null;

  // Chunks state (lazy-loaded on first visit to the Chunks tab, then paginated).
  const [chunksRequested, setChunksRequested] = useState(modes[0] === 'chunks');
  const [chunks, setChunks] = useState<DocumentChunk[]>([]);
  const [totalChunks, setTotalChunks] = useState<number | null>(null);
  const [chunksLoading, setChunksLoading] = useState(modes[0] === 'chunks');
  const [loadingMore, setLoadingMore] = useState(false);
  const [chunksError, setChunksError] = useState<string | null>(null);
  const [chunksAttempt, setChunksAttempt] = useState(0);
  const [moreDone, setMoreDone] = useState(false);
  const moreAbort = useRef<AbortController | null>(null);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  useEffect(() => {
    if (!needsTextFetch) return;
    const controller = new AbortController();
    getDocumentTextPage(file.name, page, controller.signal).then(
      (data) => {
        setLoadedText({ page, data });
        setTextFailure(null);
      },
      (error: unknown) => {
        if (isAbortError(error)) return;
        setTextFailure({ page, message: error instanceof Error ? error.message : String(error) });
      },
    );
    return () => controller.abort();
  }, [file.name, needsTextFetch, page, textAttempt]);

  useEffect(() => {
    if (!chunksRequested) return;
    const controller = new AbortController();
    getDocumentChunks(file.name, 0, CHUNK_PAGE_SIZE, controller.signal).then(
      (page) => {
        setChunks(page.chunks);
        setTotalChunks(page.total);
        setMoreDone(page.chunks.length === 0 || page.chunks.length >= page.total);
        setChunksError(null);
        setChunksLoading(false);
      },
      (error: unknown) => {
        if (isAbortError(error)) return;
        setChunksError(error instanceof Error ? error.message : String(error));
        setChunksLoading(false);
      },
    );
    return () => {
      controller.abort();
      moreAbort.current?.abort();
    };
  }, [file.name, chunksRequested, chunksAttempt]);

  function selectMode(next: PreviewMode) {
    setMode(next);
    if (next === 'chunks' && !chunksRequested) {
      setChunksRequested(true);
      setChunksLoading(true);
      setChunksError(null);
    }
  }

  function retryText() {
    setLoadedText(null);
    setTextFailure(null);
    setTextAttempt((n) => n + 1);
  }

  function retryChunks() {
    setChunksLoading(true);
    setChunksError(null);
    setMoreDone(false);
    setChunksAttempt((n) => n + 1);
  }

  async function loadMoreChunks() {
    if (moreAbort.current !== null || loadingMore || totalChunks === null || chunks.length >= totalChunks) return;
    const controller = new AbortController();
    moreAbort.current = controller;
    setLoadingMore(true);
    setChunksError(null);
    try {
      const page = await getDocumentChunks(file.name, chunks.length, CHUNK_PAGE_SIZE, controller.signal);
      setChunks((prev) => [...prev, ...page.chunks]);
      setTotalChunks(page.total);
      if (page.chunks.length === 0 || chunks.length + page.chunks.length >= page.total) {
        setMoreDone(true);
      }
    } catch (error) {
      if (!isAbortError(error)) {
        setChunksError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (moreAbort.current === controller) moreAbort.current = null;
      setLoadingMore(false);
    }
  }

  let content: ReactNode;
  if (mode === 'file' && file.type === 'pdf') {
    content = (
      <div {...stylex.props(styles.pdfWrap)}>
        <iframe
          src={`${documentFileUrl(file.name)}#navpanes=0`}
          title={`Preview of ${file.name}`}
          {...stylex.props(styles.iframe)}
        />
      </div>
    );
  } else if (mode === 'chunks') {
    let chunksBody: ReactNode;
    if (chunksLoading) {
      chunksBody = <p {...stylex.props(styles.note)}>Loading chunks…</p>;
    } else if (chunksError && chunks.length === 0) {
      chunksBody = (
        <div {...stylex.props(styles.errorBox)}>
          <p {...stylex.props(styles.errorText)}>{chunksError}</p>
          <button
            type="button"
            {...stylex.props(styles.linkButton)}
            onClick={retryChunks}
          >
            Retry
          </button>
        </div>
      );
    } else if (chunks.length === 0) {
      chunksBody = <p {...stylex.props(styles.note)}>No indexed chunks.</p>;
    } else {
      chunksBody = (
        <div {...stylex.props(styles.chunksWrap)}>
          <p {...stylex.props(styles.chunksMeta)}>
            Showing {chunks.length} of {totalChunks ?? chunks.length} chunks
            {!hasOriginal ? ' · Original file not stored' : ''}
          </p>
          {chunks.map((chunk) => {
            const pageLabel = formatPages(chunk.pages);
            return (
              <article key={chunk.index} {...stylex.props(styles.chunkCard)}>
                <div {...stylex.props(styles.chunkHead)}>
                  <span>Chunk #{chunk.index}</span>
                  {pageLabel && <span>{pageLabel}</span>}
                </div>
                <p {...stylex.props(styles.chunkText)}>{chunk.text}</p>
              </article>
            );
          })}
          {chunksError && <p {...stylex.props(styles.errorText)}>{chunksError}</p>}
          {!moreDone && totalChunks !== null && chunks.length < totalChunks && (
            <button
              type="button"
              disabled={loadingMore}
              {...stylex.props(styles.loadMore)}
              onClick={() => void loadMoreChunks()}
            >
              {loadingMore ? 'Loading…' : 'Load more'}
            </button>
          )}
        </div>
      );
    }
    content = <div {...stylex.props(styles.body)}>{chunksBody}</div>;
  } else {
    let textBody: ReactNode;
    if (textLoading) {
      textBody = <p {...stylex.props(styles.note)}>Loading file…</p>;
    } else if (textError !== null) {
      textBody = (
        <div {...stylex.props(styles.errorBox)}>
          <p {...stylex.props(styles.errorText)}>{textError}</p>
          <div {...stylex.props(styles.pagerButtons)}>
            <button
              type="button"
              {...stylex.props(styles.linkButton)}
              onClick={retryText}
            >
              Retry
            </button>
            {page > 1 && (
              <button
                type="button"
                {...stylex.props(styles.linkButton)}
                onClick={() => onPageChange(1)}
              >
                Go to page 1
              </button>
            )}
          </div>
        </div>
      );
    } else if (mode === 'preview') {
      textBody = (
        <div {...stylex.props(styles.proseBox)}>
          <div className="prose">
            <Markdown>{textPage?.content ?? ''}</Markdown>
          </div>
        </div>
      );
    } else if (mode === 'source') {
      textBody = <MarkdownSource text={textPage?.content ?? ''} wrap={wrapLines} />;
    } else {
      textBody = (
        <pre {...stylex.props(styles.pre, wrapLines && styles.preWrap)}>
          {textPage?.content ?? ''}
        </pre>
      );
    }
    const pager =
      textPage && textPage.total_pages > 1 ? (
        <div {...stylex.props(styles.pager)}>
          <span>
            Page {textPage.page} of {textPage.total_pages}
          </span>
          <div {...stylex.props(styles.pagerButtons)}>
            <button
              type="button"
              disabled={textPage.page <= 1}
              {...stylex.props(styles.linkButton, styles.linkButtonDisabled)}
              onClick={() => onPageChange(textPage.page - 1)}
            >
              Prev
            </button>
            <button
              type="button"
              disabled={textPage.page >= textPage.total_pages}
              {...stylex.props(styles.linkButton, styles.linkButtonDisabled)}
              onClick={() => onPageChange(textPage.page + 1)}
            >
              Next
            </button>
          </div>
        </div>
      ) : null;
    content = (
      <>
        {pager}
        <div {...stylex.props(styles.body)}>{textBody}</div>
      </>
    );
  }

  const showWrapToggle = mode === 'source' || (mode === 'file' && file.type === 'txt');

  return (
    <aside aria-label={`Preview ${file.name}`} {...stylex.props(styles.panel)}>
      <div {...stylex.props(styles.header)}>
        <div {...stylex.props(styles.topRow)}>
          <h2 {...stylex.props(styles.title)} title={file.name}>
            {file.name}
          </h2>
          <button
            type="button"
            aria-label="Close preview"
            title="Close (Esc)"
            {...stylex.props(styles.close)}
            onClick={onClose}
          >
            ×
          </button>
        </div>
        <div {...stylex.props(styles.controls)}>
          <div role="group" aria-label="Preview mode" {...stylex.props(styles.segments)}>
            {modes.map((option) => (
              <button
                key={option}
                type="button"
                aria-pressed={option === mode}
                {...stylex.props(styles.segment, option === mode && styles.segmentOn)}
                onClick={() => selectMode(option)}
              >
                {MODE_LABELS[option]}
              </button>
            ))}
          </div>
          <div {...stylex.props(styles.headerActions)}>
            {showWrapToggle && (
              <button
                type="button"
                aria-pressed={wrapLines}
                {...stylex.props(styles.linkButton, wrapLines && styles.toggleOn)}
                onClick={() => setWrapLines((w) => !w)}
              >
                Wrap
              </button>
            )}
            {hasOriginal && (
              <a
                href={documentFileUrl(file.name)}
                download={file.name}
                {...stylex.props(styles.linkButton)}
              >
                Download
              </a>
            )}
          </div>
        </div>
      </div>
      {content}
    </aside>
  );
}
