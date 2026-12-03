// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { FileInfo } from './api';
import { FilePreview } from './FilePreview';

const PDF: FileInfo = {
  name: 'paper.pdf',
  type: 'pdf',
  size: 102400,
  uploaded_at: '2026-11-18T10:00:00+00:00',
};

const MD: FileInfo = {
  name: 'C# notes & Q&A.md',
  type: 'md',
  size: 512,
  uploaded_at: '2026-11-18T10:00:00+00:00',
};

const DOCX: FileInfo = {
  name: 'spec.docx',
  type: 'docx',
  size: 20480,
  uploaded_at: '2026-11-18T10:00:00+00:00',
};

const MISSING_PDF: FileInfo = {
  name: 'archived.pdf',
  type: 'pdf',
  size: null,
  uploaded_at: null,
};

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

function mockServer() {
  const requests: string[] = [];
  const open: { url: string; resolve: (r: Response) => void }[] = [];
  vi.stubGlobal('fetch', (url: string) => {
    requests.push(url);
    return new Promise<Response>((resolve) => open.push({ url, resolve }));
  });
  const answer = (response: Response) => open.shift()?.resolve(response);
  return { requests, answer };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('FilePreview', () => {
  it('shows PDF iframe by default and lazy-loads chunks only when Chunks is selected', async () => {
    const { requests, answer } = mockServer();
    render(<FilePreview file={PDF} onClose={vi.fn()} />);

    const frame = screen.getByTitle('Preview of paper.pdf') as HTMLIFrameElement;
    expect(frame.getAttribute('src')).toBe('/api/documents/file?filename=paper.pdf#navpanes=0');
    expect(requests).toEqual([]);

    fireEvent.click(screen.getByRole('button', { name: 'Chunks' }));
    expect(requests).toEqual(['/api/documents/chunks?filename=paper.pdf&offset=0&limit=20']);

    // Shaped as GET /documents/chunks in app/main.py + vector_db.document_chunks.
    answer(json(200, {
      filename: 'paper.pdf',
      total: 2,
      offset: 0,
      chunks: [{ index: 0, text: 'First chunk body', pages: [1, 2] }],
    }));

    expect(await screen.findByText('First chunk body')).toBeTruthy();
    expect(screen.getByText('Chunk #0')).toBeTruthy();
    expect(screen.getByText('pp. 1–2')).toBeTruthy();
    expect(screen.getByText('Showing 1 of 2 chunks')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Load more' }));
    expect(requests).toEqual([
      '/api/documents/chunks?filename=paper.pdf&offset=0&limit=20',
      '/api/documents/chunks?filename=paper.pdf&offset=1&limit=20',
    ]);
    answer(json(200, {
      filename: 'paper.pdf',
      total: 2,
      offset: 1,
      chunks: [{ index: 1, text: 'Second chunk body', pages: [3] }],
    }));

    expect(await screen.findByText('Second chunk body')).toBeTruthy();
    expect(screen.getByText('p. 3')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Load more' })).toBeNull();
  });

  it('fetches markdown via file-text once, switches between Preview and Shiki Source, and paginates large files', async () => {
    const { requests, answer } = mockServer();
    const onPageChange = vi.fn();
    const { rerender } = render(
      <FilePreview file={MD} page={1} onPageChange={onPageChange} onClose={vi.fn()} />,
    );

    expect(requests).toEqual(['/api/documents/file-text?filename=C%23%20notes%20%26%20Q%26A.md&page=1']);
    answer(json(200, {
      filename: MD.name,
      page: 1,
      total_pages: 2,
      total_bytes: 150000,
      page_size: 102400,
      content: '# Hello\n\nSome **bold** text',
    }));

    // Preview renders markdown headings and pager bar for multi-page text files.
    expect(await screen.findByRole('heading', { name: 'Hello', level: 1 })).toBeTruthy();
    expect(screen.getByText('Page 1 of 2')).toBeTruthy();

    // Switching to Source shows raw syntax (highlighted via Shiki) without issuing a second request.
    fireEvent.click(screen.getByRole('button', { name: 'Source' }));
    await waitFor(() => expect(screen.getByText('# Hello')).toBeTruthy());
    expect(screen.getByRole('button', { name: 'Wrap' }).getAttribute('aria-pressed')).toBe('true');
    expect(requests).toHaveLength(1);

    // Clicking Next calls onPageChange(2), and rerendering with page={2} fetches page 2 only.
    fireEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(onPageChange).toHaveBeenCalledWith(2);
    rerender(<FilePreview file={MD} page={2} onPageChange={onPageChange} onClose={vi.fn()} />);
    expect(requests).toEqual([
      '/api/documents/file-text?filename=C%23%20notes%20%26%20Q%26A.md&page=1',
      '/api/documents/file-text?filename=C%23%20notes%20%26%20Q%26A.md&page=2',
    ]);
    answer(json(200, {
      filename: MD.name,
      page: 2,
      total_pages: 2,
      total_bytes: 150000,
      page_size: 102400,
      content: 'Page two content',
    }));
    expect(await screen.findByText('Page two content')).toBeTruthy();
  });

  it('limits docx to Chunks with a Download link, and omits Download when original is missing', async () => {
    const { requests, answer } = mockServer();
    const { rerender } = render(<FilePreview key={DOCX.name} file={DOCX} onClose={vi.fn()} />);

    expect(screen.queryByRole('button', { name: 'File' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Chunks' })).toBeTruthy();
    const download = screen.getByRole('link', { name: 'Download' }) as HTMLAnchorElement;
    expect(download.getAttribute('href')).toBe('/api/documents/file?filename=spec.docx');
    expect(requests).toEqual(['/api/documents/chunks?filename=spec.docx&offset=0&limit=20']);

    answer(json(200, {
      filename: 'spec.docx',
      total: 1,
      offset: 0,
      chunks: [{ index: 0, text: 'Docx text', pages: [] }],
    }));
    expect(await screen.findByText('Docx text')).toBeTruthy();

    rerender(<FilePreview key={MISSING_PDF.name} file={MISSING_PDF} onClose={vi.fn()} />);
    expect(screen.queryByRole('button', { name: 'File' })).toBeNull();
    expect(screen.queryByRole('link', { name: 'Download' })).toBeNull();
    answer(json(200, {
      filename: 'archived.pdf',
      total: 1,
      offset: 0,
      chunks: [{ index: 0, text: 'Archived chunk', pages: [1] }],
    }));
    await waitFor(() =>
      expect(screen.getByText(/Original file not stored/)).toBeTruthy(),
    );
  });

  it('closes on Escape and Close button', () => {
    mockServer();
    const onClose = vi.fn();
    render(<FilePreview file={PDF} onClose={onClose} />);
    fireEvent.keyDown(window, { key: 'Escape' });
    fireEvent.click(screen.getByRole('button', { name: 'Close preview' }));
    expect(onClose).toHaveBeenCalledTimes(2);
  });
});
