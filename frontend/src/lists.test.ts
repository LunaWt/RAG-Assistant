import { describe, expect, it } from 'vitest';
import type { FileInfo, SessionInfo } from './api';
import { filterAndSortFiles, filterSessions, groupFiles, presentTypes, sidebarSessions } from './lists';
import { filesHref, parseRoute } from './route';

const file = (
  name: string,
  type: string,
  size: number | null,
  uploaded_at: string | null,
): FileInfo => ({ name, type, size, uploaded_at });

const session = (id: number, pinned = false): SessionInfo => ({
  id,
  title: `chat ${id}`,
  created_at: '2026-10-01T00:00:00Z',
  pinned,
  last_activity: '2026-10-01T00:00:00Z',
});

const ids = (list: SessionInfo[]) => list.map((s) => s.id);

describe('sidebarSessions', () => {
  it('without pins shows the six most recent and no pinned slot', () => {
    const { pinned, recent } = sidebarSessions([1, 2, 3, 4, 5, 6, 7, 8].map((id) => session(id)));
    expect(pinned).toEqual([]);
    expect(ids(recent)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('pinned and recent share the six slots, and a pinned one is not repeated in recent', () => {
    const list = [session(1), session(2, true), session(3), session(4), session(5, true),
      session(6), session(7), session(8)];
    const { pinned, recent } = sidebarSessions(list);
    expect(ids(pinned)).toEqual([2, 5]);
    expect(ids(recent)).toEqual([1, 3, 4, 6]);
  });

  it('more than six pins fill the whole limit with pins', () => {
    const list = [9, 8, 7, 6, 5, 4, 3].map((id) => session(id, true)).concat(session(1));
    const { pinned, recent } = sidebarSessions(list);
    expect(ids(pinned)).toEqual([9, 8, 7, 6, 5, 4]);
    expect(recent).toEqual([]);
  });
});

describe('filterSessions', () => {
  const sample: SessionInfo[] = [
    { ...session(1, false), title: 'Transformer RoPE notes' },
    { ...session(2, true), title: 'RAG evals' },
    { ...session(3, false), title: 'rag prompt tuning' },
    { ...session(4, true), title: 'Docker compose debug' },
  ];

  it('splits pinned before recent while preserving server order and filtering case-insensitively', () => {
    const all = filterSessions(sample, '');
    expect(ids(all.pinned)).toEqual([2, 4]);
    expect(ids(all.recent)).toEqual([1, 3]);

    const searched = filterSessions(sample, '  RAG ');
    expect(ids(searched.pinned)).toEqual([2]);
    expect(ids(searched.recent)).toEqual([3]);

    const pinnedOnly = filterSessions(sample, 'rag', true);
    expect(ids(pinnedOnly.pinned)).toEqual([2]);
    expect(pinnedOnly.recent).toEqual([]);
  });
});

describe('parseRoute', () => {
  it('maps each hash to its screen and anything unknown to a new chat', () => {
    expect(parseRoute('#/files')).toEqual({ screen: 'files', file: null, page: 1 });
    expect(parseRoute('#/files?file=')).toEqual({ screen: 'files', file: null, page: 1 });
    expect(parseRoute('#/files?file=big.md&page=3')).toEqual({ screen: 'files', file: 'big.md', page: 3 });
    expect(parseRoute('#/files?file=big.md&page=0')).toEqual({ screen: 'files', file: 'big.md', page: 1 });
    expect(parseRoute('#/sessions')).toEqual({ screen: 'sessions' });
    expect(parseRoute('#/chat/42')).toEqual({ screen: 'chat', sessionId: 42 });
    expect(parseRoute('')).toEqual({ screen: 'chat', sessionId: null });
    expect(parseRoute('#/chat/abc')).toEqual({ screen: 'chat', sessionId: null });
    expect(parseRoute('#/files/extra')).toEqual({ screen: 'chat', sessionId: null });
  });

  it('round-trips filenames with spaces, Cyrillic, #, &, +, and page numbers through filesHref', () => {
    expect(filesHref(null)).toBe('#/files');
    expect(filesHref('big.md', 1)).toBe('#/files?file=big.md');
    expect(filesHref('big.md', 3)).toBe('#/files?file=big.md&page=3');
    for (const name of ['paper.pdf', 'C# notes & Q&A.md', 'a+b=c 2026.txt', 'отчёт №1.pdf']) {
      expect(parseRoute(filesHref(name))).toEqual({ screen: 'files', file: name, page: 1 });
      expect(parseRoute(filesHref(name, 2))).toEqual({ screen: 'files', file: name, page: 2 });
    }
  });
});

describe('presentTypes', () => {
  it('returns unique extensions in alphabetical order', () => {
    const files = [
      file('b.pdf', 'pdf', 100, '2026-10-10T00:00:00Z'),
      file('a.md', 'md', 50, '2026-10-12T00:00:00Z'),
      file('c.pdf', 'pdf', 200, '2026-10-13T00:00:00Z'),
      file('notes.docx', 'docx', 300, null),
    ];
    expect(presentTypes(files)).toEqual(['docx', 'md', 'pdf']);
    expect(presentTypes([])).toEqual([]);
  });
});

describe('filterAndSortFiles', () => {
  const sample = [
    file('zeta.pdf', 'pdf', 500, '2026-10-10T10:00:00Z'),
    file('Alpha.MD', 'md', 0, '2026-10-12T10:00:00Z'),
    file('orphan-b.pdf', 'pdf', null, null),
    file('orphan-a.pdf', 'pdf', null, null),
    file('beta-report.pdf', 'pdf', 1200, '2026-10-12T10:00:00Z'),
  ];

  it('filters by trimmed case-insensitive query and exact type without mutating input', () => {
    const frozen = Object.freeze([...sample]);
    const names = (res: FileInfo[]) => res.map((f) => f.name);

    expect(names(filterAndSortFiles(frozen as FileInfo[], { query: '  ALPHA ', type: null, sortBy: 'date' })))
      .toEqual(['Alpha.MD']);
    expect(names(filterAndSortFiles(frozen as FileInfo[], { query: '   ', type: 'pdf', sortBy: 'date' })))
      .toEqual(['beta-report.pdf', 'zeta.pdf', 'orphan-a.pdf', 'orphan-b.pdf']);
    expect(names(filterAndSortFiles(frozen as FileInfo[], { query: 'missing', type: null, sortBy: 'date' })))
      .toEqual([]);
  });

  it('sorts by date newest first, nulls last, breaking ties alphabetically by name', () => {
    const res = filterAndSortFiles(sample, { query: '', type: null, sortBy: 'date' });
    expect(res.map((f) => f.name)).toEqual([
      'Alpha.MD',
      'beta-report.pdf',
      'zeta.pdf',
      'orphan-a.pdf',
      'orphan-b.pdf',
    ]);
  });

  it('sorts by size largest first, keeping 0-byte files ahead of null sizes', () => {
    const res = filterAndSortFiles(sample, { query: '', type: null, sortBy: 'size' });
    expect(res.map((f) => f.name)).toEqual([
      'beta-report.pdf',
      'zeta.pdf',
      'Alpha.MD',
      'orphan-a.pdf',
      'orphan-b.pdf',
    ]);
  });
});

describe('groupFiles', () => {
  const now = Date.parse('2026-11-13T12:00:00Z');

  it('returns an empty list when given no files under any grouping mode', () => {
    expect(groupFiles([], 'none', now)).toEqual([]);
    expect(groupFiles([], 'type', now)).toEqual([]);
    expect(groupFiles([], 'date', now)).toEqual([]);
  });

  it('wraps all files into one unheaded group when groupBy is none', () => {
    const items = [
      file('a.pdf', 'pdf', 200, '2026-11-13T10:00:00Z'),
      file('b.md', 'md', 100, '2026-11-10T10:00:00Z'),
    ];
    expect(groupFiles(items, 'none', now)).toEqual([{ heading: null, files: items }]);
  });

  it('groups by uppercase type alphabetically while keeping intra-group order', () => {
    // Input is ordered by size descending: big.pdf (900), table.xlsx (500), spec.md (300), small.pdf (50).
    const bySize = [
      file('big.pdf', 'pdf', 900, '2026-11-01T00:00:00Z'),
      file('table.xlsx', 'xlsx', 500, '2026-11-02T00:00:00Z'),
      file('spec.md', 'md', 300, '2026-11-03T00:00:00Z'),
      file('small.pdf', 'pdf', 50, '2026-11-13T00:00:00Z'),
    ];
    const groups = groupFiles(bySize, 'type', now);
    expect(groups.map((g) => [g.heading, g.files.map((f) => f.name)])).toEqual([
      ['MD', ['spec.md']],
      ['PDF', ['big.pdf', 'small.pdf']],
      ['XLSX', ['table.xlsx']],
    ]);
  });

  it('groups by date buckets from Today to Unknown in chronological bucket order, omitting empty buckets', () => {
    // Input is ordered by size descending so an Older file arrives before a Today file.
    const bySize = [
      file('archive-2024.pdf', 'pdf', 5000, '2024-05-01T12:00:00Z'),
      file('orphan.pdf', 'pdf', 4000, null),
      file('spring.pdf', 'pdf', 3000, '2026-05-01T12:00:00Z'),
      file('october.md', 'md', 2000, '2026-10-25T12:00:00Z'),
      file('monday-big.md', 'md', 1500, '2026-11-09T12:00:00Z'),
      file('fresh.txt', 'txt', 800, '2026-11-13T08:00:00Z'),
      file('monday-small.md', 'md', 200, '2026-11-10T12:00:00Z'),
    ];
    const groups = groupFiles(bySize, 'date', now);
    expect(groups.map((g) => [g.heading, g.files.map((f) => f.name)])).toEqual([
      ['Today', ['fresh.txt']],
      ['Last 7 days', ['monday-big.md', 'monday-small.md']],
      ['Last month', ['october.md']],
      ['Last year', ['spring.pdf']],
      ['Older', ['archive-2024.pdf']],
      ['Unknown', ['orphan.pdf']],
    ]);

    const sparse = [file('october.md', 'md', 2000, '2026-10-25T12:00:00Z')];
    expect(groupFiles(sparse, 'date', now).map((g) => g.heading)).toEqual(['Last month']);
  });
});
