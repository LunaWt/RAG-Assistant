import { useCallback, useEffect, useState } from 'react';

export type FileInfo = {
  name: string;
  type: string;
  /** Null when the document is indexed but its original is no longer stored. */
  size: number | null;
  uploaded_at: string | null;
};

export type SessionInfo = {
  id: number;
  title: string;
  created_at: string;
  pinned: boolean;
  /** Time of the latest message; null for a session without messages. */
  last_activity: string | null;
};

export type StoredBlock = {
  type: string;
  content: string;
};

export type StoredMessage = {
  id: number;
  role: string;
  blocks: StoredBlock[];
};

export type SessionDetail = {
  id: number;
  title: string;
  messages: StoredMessage[];
};

export type JobInfo = {
  job_id: string;
  filename: string;
  status: 'pending' | 'running' | 'done' | 'error';
  stage: 'queued' | 'parsing' | 'chunking' | 'embedding' | 'done' | 'failed';
  progress: number;
  pages: number;
  failed_pages: number;
  chunks: number;
  error: string | null;
};

export type DocumentTextPage = {
  filename: string;
  page: number;
  total_pages: number;
  total_bytes: number;
  page_size: number;
  content: string;
};

export type DocumentChunk = {
  index: number;
  text: string;
  pages: number[];
};

export type DocumentChunksPage = {
  filename: string;
  total: number;
  offset: number;
  chunks: DocumentChunk[];
};

export class HttpError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** The server's own `detail` when it sent one as text, else the status line. */
async function httpError(response: Response, request: string): Promise<HttpError> {
  const body = await response.json().catch(() => null);
  const detail = typeof body?.detail === 'string' ? body.detail : `${request} answered ${response.status}`;
  return new HttpError(response.status, detail);
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`/api${path}`);
  if (!response.ok) throw await httpError(response, `GET ${path}`);
  return (await response.json()) as T;
}

/** Starts indexing on the server and returns the job to follow. */
export async function uploadDocument(file: File): Promise<string> {
  const form = new FormData();
  form.append('file', file);
  const response = await fetch('/api/upload-document', { method: 'POST', body: form });
  if (!response.ok) throw await httpError(response, 'POST /upload-document');
  return ((await response.json()) as { job_id: string }).job_id;
}

export const getJob = (jobId: string) => getJson<JobInfo>(`/jobs/${jobId}`);

export const listFiles = () =>
  getJson<{ files: FileInfo[] }>('/documents/files').then((body) => body.files);

/** Direct URL for inline PDF viewing or downloading the stored original. */
export const documentFileUrl = (filename: string) =>
  `/api/documents/file?filename=${encodeURIComponent(filename)}`;

export async function getDocumentTextPage(
  filename: string,
  page = 1,
  signal?: AbortSignal,
): Promise<DocumentTextPage> {
  const query = `filename=${encodeURIComponent(filename)}&page=${page}`;
  const response = await fetch(`/api/documents/file-text?${query}`, { signal });
  if (!response.ok) throw await httpError(response, 'GET /documents/file-text');
  return (await response.json()) as DocumentTextPage;
}

export async function getDocumentChunks(
  filename: string,
  offset = 0,
  limit = 20,
  signal?: AbortSignal,
): Promise<DocumentChunksPage> {
  const query = `filename=${encodeURIComponent(filename)}&offset=${offset}&limit=${limit}`;
  const response = await fetch(`/api/documents/chunks?${query}`, { signal });
  if (!response.ok) throw await httpError(response, 'GET /documents/chunks');
  return (await response.json()) as DocumentChunksPage;
}

/** Removes the document's chunks and its stored original. A 404 means it is already gone. */
export async function deleteFile(filename: string): Promise<void> {
  // Encoded so that `#` or `&` in a name stays in the value instead of ending the query.
  const response = await fetch(`/api/documents?filename=${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  });
  if (!response.ok) throw await httpError(response, 'DELETE /documents');
}

export const listSessions = () => getJson<SessionInfo[]>('/sessions');

export async function createSession(): Promise<SessionInfo> {
  const response = await fetch('/api/sessions', { method: 'POST' });
  if (!response.ok) throw await httpError(response, 'POST /sessions');
  return (await response.json()) as SessionInfo;
}

export type SessionPatch = {
  title?: string;
  pinned?: boolean;
};

export type UpdatedSession = {
  id: number;
  title: string;
  pinned: boolean;
};

export async function updateSession(
  sessionId: number,
  patch: SessionPatch,
): Promise<UpdatedSession> {
  const response = await fetch(`/api/sessions/${sessionId}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  if (!response.ok) throw await httpError(response, `PUT /sessions/${sessionId}`);
  return (await response.json()) as UpdatedSession;
}

export async function deleteSession(sessionId: number): Promise<void> {
  const response = await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' });
  if (!response.ok) throw await httpError(response, `DELETE /sessions/${sessionId}`);
}

export async function getSessionMessages(
  sessionId: number,
  signal?: AbortSignal,
): Promise<SessionDetail> {
  const response = await fetch(`/api/sessions/${sessionId}/messages`, { signal });
  if (!response.ok) throw await httpError(response, `GET /sessions/${sessionId}/messages`);
  return (await response.json()) as SessionDetail;
}

export type Loaded<T> = {
  data: T | null;
  error: string | null;
  reload: () => void;
};

/**
 * Data fetched once on mount and again on reload(). A failed reload keeps the last good data,
 * so a list does not blank out because one refresh failed.
 */
export function useLoaded<T>(load: () => Promise<T>): Loaded<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    let current = true;
    load().then(
      (value) => {
        if (!current) return;
        setData(value);
        setError(null);
      },
      (failure: unknown) => {
        if (current) setError(failure instanceof Error ? failure.message : String(failure));
      },
    );
    // A response that arrives after a newer request started is dropped, not shown.
    return () => {
      current = false;
    };
  }, [load, version]);

  const reload = useCallback(() => setVersion((v) => v + 1), []);
  return { data, error, reload };
}
