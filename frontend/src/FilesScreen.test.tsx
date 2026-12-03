// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { FileInfo, Loaded } from './api';
import { FilesScreen } from './FilesScreen';
import type { Uploads } from './uploads';

// Shaped as GET /documents/files sends them (list_document_files in app/main.py).
const FILES: FileInfo[] = [
  { name: 'kimi-k3.pdf', type: 'pdf', size: 1420800, uploaded_at: '2026-10-18T14:22:10+00:00' },
  { name: 'C# notes & Q&A.md', type: 'md', size: 2048, uploaded_at: '2026-11-13T09:00:00+00:00' },
];

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

/** The server: records each request and holds its answer until the test gives one. */
function server() {
  const requests: string[] = [];
  const open: ((response: Response) => void)[] = [];
  vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
    requests.push(`${init?.method ?? 'GET'} ${url}`);
    return new Promise<Response>((resolve) => open.push(resolve));
  });
  const answer = (response: Response) => open.shift()?.(response);
  return { requests, answer };
}

const loaded = (data: FileInfo[] = FILES): Loaded<FileInfo[]> => ({
  data,
  error: null,
  reload: vi.fn(),
});

const emptyUploads = (): Uploads => ({
  uploads: [],
  add: vi.fn(),
  index: vi.fn(),
  dismiss: vi.fn(),
});

/** The screen over a loaded list; returns the list's reload, which the screen calls. */
function show() {
  const files = loaded();
  render(<FilesScreen files={files} uploads={emptyUploads()} />);
  return files.reload;
}

const row = (name: string) => within(screen.getByRole('listitem', { name }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('FilesScreen delete', () => {
  it('asks before deleting, and No sends nothing', () => {
    const { requests } = server();
    show();
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'No' }));
    expect(row('kimi-k3.pdf').getByRole('button', { name: 'Delete' })).toBeTruthy();
    expect(requests).toEqual([]);
  });

  it('deletes once under the encoded name, holds the row while in flight, then reloads', async () => {
    const { requests, answer } = server();
    const reload = show();
    const name = 'C# notes & Q&A.md';
    fireEvent.click(row(name).getByRole('button', { name: 'Delete' }));
    const yes = row(name).getByRole('button', { name: 'Yes' });
    fireEvent.click(yes);
    fireEvent.click(yes);

    expect(requests).toEqual(['DELETE /api/documents?filename=C%23%20notes%20%26%20Q%26A.md']);
    expect(row(name).getByText('Deleting…')).toBeTruthy();
    const other = row('kimi-k3.pdf').getByRole<HTMLButtonElement>('button', { name: 'Delete' });
    expect(other.disabled).toBe(true);
    expect(reload).not.toHaveBeenCalled();

    // The body delete_document in app/main.py sends on success.
    answer(json(200, {
      status: 'success',
      filename: name,
      chunks_removed: 1,
      message: `Deleted ${name} (1 chunks)`,
    }));
    await waitFor(() => expect(reload).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(row(name).getByRole('button', { name: 'Delete' })).toBeTruthy());
    expect(row(name).queryByRole('button', { name: 'Yes' })).toBeNull();
  });

  it('takes a 404 as already deleted: reloads and shows no error', async () => {
    const { answer } = server();
    const reload = show();
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'Yes' }));

    answer(json(404, { detail: 'Document not found: kimi-k3.pdf' }));
    await waitFor(() => expect(reload).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(row('kimi-k3.pdf').getByRole('button', { name: 'Delete' })).toBeTruthy());
    expect(screen.queryByText('Document not found: kimi-k3.pdf')).toBeNull();
  });

  it('keeps the row on any other failure, says why, and clears that on the next attempt', async () => {
    const { answer } = server();
    show();
    const kimi = () => row('kimi-k3.pdf');
    fireEvent.click(kimi().getByRole('button', { name: 'Delete' }));
    fireEvent.click(kimi().getByRole('button', { name: 'Yes' }));

    // An unhandled server error: Starlette answers 500 with plain text, no JSON detail.
    answer(new Response('Internal Server Error', { status: 500 }));
    expect(await kimi().findByText('DELETE /documents answered 500')).toBeTruthy();
    const again = kimi().getByRole<HTMLButtonElement>('button', { name: 'Delete' });
    expect(again.disabled).toBe(false);

    fireEvent.click(again);
    fireEvent.click(kimi().getByRole('button', { name: 'Yes' }));
    expect(kimi().queryByText('DELETE /documents answered 500')).toBeNull();
  });
});

describe('FilesScreen toolbar', () => {
  it('filters rows by search query and keeps the search box when nothing matches', () => {
    show()
    const input = screen.getByRole('searchbox', { name: 'Search files' })
    fireEvent.change(input, { target: { value: 'kimi-k3.pdf' } })
    expect(screen.getByText('kimi-k3.pdf')).toBeTruthy()
    expect(screen.queryByText('C# notes & Q&A.md')).toBeNull()
    fireEvent.change(input, { target: { value: 'Nothing' } })
    expect(screen.queryByText('kimi-k3.pdf')).toBeNull()
    expect(screen.queryByText('No files match.')).toBeTruthy()
    expect(screen.queryByRole('searchbox', { name: 'Search files' })).toBeTruthy()
  });

  it('shows and hides type group headings when switching Group', () => {
    show()
    const type = screen.getByRole('group', { name: 'Group'} )
    fireEvent.click(within(type).getByRole('button', { name: 'Type' }))
    expect(screen.getByText('MD · 1')).toBeTruthy()
    expect(screen.getByText('PDF · 1')).toBeTruthy()
    fireEvent.click(within(type).getByRole('button', { name: 'None' }))
    expect(screen.queryByText('MD · 1')).toBeNull()
  });

  it('drops a stale type filter when the last file of that type disappears on rerender', () => {
    const { rerender } = render(<FilesScreen files={loaded(FILES)} uploads={emptyUploads()} />)
    const type = screen.getByRole('group', { name: 'Type'} )
    fireEvent.click(within(type).getByRole('button', { name: 'MD' }))
    expect(screen.getByText('C# notes & Q&A.md')).toBeTruthy()
    expect(screen.queryByText('kimi-k3.pdf')).toBeNull()
    rerender(<FilesScreen files={loaded([FILES[0]])} uploads={emptyUploads()} />)
    expect(screen.queryByText('No files match.')).toBeNull()
    expect(screen.getByText('kimi-k3.pdf')).toBeTruthy()
    expect(screen.queryByRole('group', { name: 'Type' })).toBeNull()
  });
});

describe('FilesScreen preview integration', () => {
  it('closes preview when the open file is deleted, but keeps preview if user switched files mid-delete', async () => {
    const { answer } = server();
    const onSelectFile = vi.fn();
    const { rerender } = render(
      <FilesScreen
        files={loaded(FILES)}
        uploads={emptyUploads()}
        selectedFile="kimi-k3.pdf"
        onSelectFile={onSelectFile}
      />,
    );

    // Delete kimi-k3.pdf while it is open in preview -> closes preview on success.
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'Yes' }));
    answer(json(200, { status: 'success', filename: 'kimi-k3.pdf', chunks_removed: 2, message: 'ok' }));
    await waitFor(() => expect(onSelectFile).toHaveBeenCalledWith(null));

    // Now start deleting kimi-k3.pdf while it is open, then switch preview to the other file before DELETE resolves.
    onSelectFile.mockClear();
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'Delete' }));
    fireEvent.click(row('kimi-k3.pdf').getByRole('button', { name: 'Yes' }));
    rerender(
      <FilesScreen
        files={loaded(FILES)}
        uploads={emptyUploads()}
        selectedFile="C# notes & Q&A.md"
        onSelectFile={onSelectFile}
      />,
    );
    answer(json(200, { status: 'success', filename: 'kimi-k3.pdf', chunks_removed: 2, message: 'ok' }));
    await waitFor(() => expect(row('kimi-k3.pdf').getByRole('button', { name: 'Delete' })).toBeTruthy());
    expect(onSelectFile).not.toHaveBeenCalledWith(null);
  });
});
