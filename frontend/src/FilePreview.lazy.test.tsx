// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { FilePreview } from './FilePreview';

const shiki = vi.hoisted(() => ({ loads: 0 }));
vi.mock('./shikiHighlight', async (importOriginal) => {
  shiki.loads += 1;
  return importOriginal<typeof import('./shikiHighlight')>();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('loads Shiki only on Source and preserves the exact text while highlighting', async () => {
  const content = '# Notes\n\n**Hello**';
  const file = { name: 'notes.md', type: 'md', size: content.length, uploaded_at: null };
  const fetchText = vi.fn(async () => Response.json({
    filename: file.name, page: 1, total_pages: 1, page_size: 102400, total_bytes: file.size, content,
  }));
  vi.stubGlobal('fetch', fetchText);

  const { container } = render(<FilePreview file={file} onClose={vi.fn()} />);
  await screen.findByRole('heading', { name: 'Notes' });
  expect(shiki.loads).toBe(0);

  fireEvent.click(screen.getByRole('button', { name: 'Source' }));
  expect(container.querySelector('pre')?.textContent).toBe(content);
  await waitFor(() => expect(container.querySelector('pre span[style*="color"]')).not.toBeNull(), {
    timeout: 5000,
  });
  expect(container.querySelector('pre')?.textContent).toBe(content);
  expect(shiki.loads).toBe(1);
  expect(fetchText).toHaveBeenCalledTimes(1);
});
