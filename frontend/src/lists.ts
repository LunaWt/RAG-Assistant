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
  let newFiles = files.filter((file) => {
    const name = file.name.trim().toLowerCase()
    return name.includes(filter.query.trim().toLowerCase())
  })
  if (filter.type !== null) {
    newFiles = newFiles.filter((file) => file.type === filter.type)
  }
  if (filter.sortBy === 'date') {
      newFiles = newFiles.sort((a, b) => {
        const aData = a.uploaded_at ? Date.parse(a.uploaded_at) : -Infinity
        const bData = b.uploaded_at ? Date.parse(b.uploaded_at) : -Infinity
        if (aData !== bData) {return bData - aData}
        return a.name.localeCompare(b.name)
      })
  } 
  else {
    newFiles = newFiles.sort((a, b) => {
      const aSize = a.size !== null ? a.size : -Infinity
      const bSize = b.size !== null ? b.size : -Infinity
      if (aSize !== bSize) { return bSize - aSize }
      return a.name.localeCompare(b.name)
    })
  }
  return newFiles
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
  if (!files || files.length === 0) { return [] }
  if (groupBy === 'none') {return [{heading: null, files: files}]}
  else if (groupBy === 'type') {
    const groups: FileGroup[] = []
    const fileTypes = presentTypes(files)
    for (const type of fileTypes) {
      groups.push({heading: type.toUpperCase(), files: files.filter((file) => file.type === type)})
    }
    return groups
  }
  else {
    const groups: FileGroup[] = []
    const groupsHeadings = ['Today', 'Last 7 days', 'Last month', 'Last year', 'Older', 'Unknown']
    for (const heading of groupsHeadings) { groups.push({heading: heading, files: files.map((file) => {
      if (heading === 'Today') {
        const date = file.uploaded_at ? Date.parse(file.uploaded_at) : null
        if (date !== null) {
          const days = (nowMs - date) / 86400000
          if (days < 1.0) return file
        }
      }
      else if (heading === 'Last 7 days') {
        const date = file.uploaded_at ? Date.parse(file.uploaded_at) : null
        if (date !== null) {
          const days = (nowMs - date) / 86400000
          if (days < 7.0 && days >= 1.0) return file
        }
      }
      else if (heading === 'Last month') {
        const date = file.uploaded_at ? Date.parse(file.uploaded_at) : null
        if (date !== null) {
          const days = (nowMs - date) / 86400000
          if (days < 30.0 && days >= 7.0) return file
        }
      }
      else if (heading === 'Last year') {
        const date = file.uploaded_at ? Date.parse(file.uploaded_at) : null
        if (date !== null) {
          const days = (nowMs - date) / 86400000
          if (days < 365.0 && days >= 30.0) return file
        }
      }
      else if (heading === 'Older') {
        const date = file.uploaded_at ? Date.parse(file.uploaded_at) : null
        if (date !== null) {
          const days = (nowMs - date) / 86400000
          if (days >= 365.0) return file
        }
      }
      else if (heading === 'Unknown') {
        const date = file.uploaded_at ? Date.parse(file.uploaded_at) : null
        if (date === null) return file
      }
      }).filter((file) => file !== undefined)})
    }
    return groups.filter((group) => group.files.length !== 0)
  }
}

