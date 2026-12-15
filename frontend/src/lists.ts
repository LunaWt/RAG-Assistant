import type { FileInfo, SessionInfo } from './api';

/**
 * The sidebar's sessions: pinned ones in their own slot, then the most recent unpinned, all
 * within one shared limit (Luna, 17 Oct 2026). The input is already newest first.
 */
export function sidebarSessions(
  sessions: SessionInfo[],
  limit = 6,
): { pinned: SessionInfo[]; recent: SessionInfo[] } {
  const pinned = sessions.filter((s) => s.pinned).slice(0, limit);
  const recent = sessions.filter((s) => !s.pinned).slice(0, limit - pinned.length);
  return { pinned, recent };
}

/** Filters sessions by title and splits them into pinned first, then recent (preserving server order). */
export function filterSessions(
  sessions: SessionInfo[],
  query: string,
  pinnedOnly = false,
): { pinned: SessionInfo[]; recent: SessionInfo[] } {
  const needle = query.trim().toLowerCase();
  const matched = needle
    ? sessions.filter((s) => s.title.toLowerCase().includes(needle))
    : sessions;
  const pinned = matched.filter((s) => s.pinned);
  const recent = pinnedOnly ? [] : matched.filter((s) => !s.pinned);
  return { pinned, recent };
}

/** The newest few files for the sidebar; the server sorts by upload time, newest first. */
export function sidebarFiles(files: FileInfo[], limit = 3): FileInfo[] {
  return files.slice(0, limit);
}

export type FileSort = 'date' | 'size';

export type FileFilter = {
  query: string;
  type: string | null;
  sortBy: FileSort;
};

export function presentTypes(files: FileInfo[]): string[] {
  return [...new Set(files.map((file) => file.type))].sort()

}

export function filterAndSortFiles(files: FileInfo[], filter: FileFilter): FileInfo[] {
  const needle = filter.query.trim().toLowerCase();
  const matches = files.filter(file =>
    (filter.type === null || file.type === filter.type)
    && (!needle || file.name.toLowerCase().includes(needle)),
  );
  if (filter.sortBy === 'date') {
    // Parse once per match, not twice per comparison. Sort the decorated copy only.
    return matches
      .map(file => ({ file, time: file.uploaded_at ? Date.parse(file.uploaded_at) : -Infinity }))
      .sort((a, b) => a.time === b.time ? a.file.name.localeCompare(b.file.name) : b.time - a.time)
      .map(item => item.file);
  }
  return matches.sort((a, b) => {
    const left = a.size ?? -Infinity;
    const right = b.size ?? -Infinity;
    return left === right ? a.name.localeCompare(b.name) : right - left;
  });
}

export type FileGroupBy = 'none' | 'type' | 'date';

export type FileGroup = {
  heading: string | null;
  files: FileInfo[];
};

export function groupFiles(
  files: FileInfo[],
  groupBy: FileGroupBy,
  nowMs: number = Date.now(),
): FileGroup[] {
  if (!files || files.length === 0) return [];
  if (groupBy === 'none') return [{ heading: null, files }];
  if (groupBy === 'type') {
    const buckets = new Map<string, FileInfo[]>();
    for (const file of files) {
      const bucket = buckets.get(file.type);
      if (bucket) bucket.push(file);
      else buckets.set(file.type, [file]);
    }
    return [...buckets.keys()].sort().map(type => ({
      heading: type.toUpperCase(),
      files: buckets.get(type)!,
    }));
  }

  const headings = ['Today', 'Last 7 days', 'Last month', 'Last year', 'Older', 'Unknown'];
  const groups = headings.map(heading => ({ heading, files: [] as FileInfo[] }));
  for (const file of files) {
    if (!file.uploaded_at) {
      groups[5].files.push(file);
      continue;
    }
    const days = (nowMs - Date.parse(file.uploaded_at)) / 86_400_000;
    // Preserve the previous filters: malformed dates match no time interval.
    if (Number.isNaN(days)) continue;
    const index = days < 1 ? 0 : days < 7 ? 1 : days < 30 ? 2 : days < 365 ? 3 : 4;
    groups[index].files.push(file);
  }
  return groups.filter(group => group.files.length > 0);
}
