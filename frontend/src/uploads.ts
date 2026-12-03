import { useRef, useState } from 'react';
import { getJob, HttpError, type JobInfo, uploadDocument } from './api';

export const POLL_MS = 1000;
// A dropped poll is not a failed index: failing the row there would invite a ↻ that re-runs
// the paid vision transcription while the first run is still going on the server.
const POLL_FAILURES_TO_GIVE_UP = 5;

export type UploadPhase = 'selected' | 'sending' | 'indexing' | 'done' | 'failed';

export type Upload = {
  key: number;
  /** Kept in browser memory: the server drops its staged copy on failure, so ↻ sends it again. */
  file: File;
  phase: UploadPhase;
  /** Set while the server may still be working on the file, so ↻ follows it instead of resending. */
  jobId: string | null;
  job: JobInfo | null;
  error: string | null;
};

export type UploadPatch = Partial<Pick<Upload, 'phase' | 'jobId' | 'job' | 'error'>>;

const message = (failure: unknown) =>
  failure instanceof Error ? failure.message : String(failure);

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Sends one file and follows its job to the end, reporting each change. Never throws.
 * Given the job of an earlier run, it only follows that job: the file is not sent again.
 */
export async function runUpload(
  file: File,
  report: (patch: UploadPatch) => void,
  jobId: string | null = null,
): Promise<void> {
  if (jobId === null) {
    report({ phase: 'sending', job: null, error: null });
    try {
      jobId = await uploadDocument(file);
    } catch (failure) {
      report({ phase: 'failed', error: message(failure) });
      return;
    }
  }

  report({ phase: 'indexing', jobId, error: null });
  let failedPolls = 0;
  for (;;) {
    await sleep(POLL_MS);
    let job: JobInfo;
    try {
      job = await getJob(jobId);
    } catch (failure) {
      // Jobs live in the server's memory, so after a restart the job is simply unknown.
      if (failure instanceof HttpError && failure.status === 404) {
        report({ phase: 'failed', jobId: null, error: 'The server no longer knows this job' });
        return;
      }
      failedPolls += 1;
      if (failedPolls >= POLL_FAILURES_TO_GIVE_UP) {
        // The job keeps running on the server; only the browser lost sight of it.
        report({ phase: 'failed', error: message(failure) });
        return;
      }
      continue;
    }
    failedPolls = 0;
    if (job.status === 'done') {
      report({ phase: 'done', jobId: null, job });
      return;
    }
    if (job.status === 'error') {
      report({ phase: 'failed', jobId: null, job, error: job.error });
      return;
    }
    report({ job });
  }
}

export type Uploads = {
  uploads: Upload[];
  add: (files: Iterable<File>) => void;
  /** Index a selected row, or ↻ a failed one. */
  index: (upload: Upload) => void;
  dismiss: (key: number) => void;
};

/** Uploads in flight. App owns it above the router, like the chat, so a screen change keeps them. */
export function useUploads(onIndexed: () => void): Uploads {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const nextKey = useRef(0);
  const inFlight = useRef<Set<number>>(new Set());

  const patch = (key: number, change: UploadPatch) =>
    setUploads((list) => list.map((u) => (u.key === key ? { ...u, ...change } : u)));

  return {
    uploads,
    add: (files) => {
      const rows = Array.from(files, (file): Upload => ({
        key: nextKey.current++,
        file,
        phase: 'selected',
        jobId: null,
        job: null,
        error: null,
      }));
      setUploads((list) => [...list, ...rows]);
    },
    index: (upload) => {
      if (inFlight.current.has(upload.key)) return;
      if (upload.phase !== 'selected' && upload.phase !== 'failed') return;
      inFlight.current.add(upload.key);
      const report = (change: UploadPatch) => {
        patch(upload.key, change);
        if (change.phase === 'done') onIndexed();
      };
      void runUpload(upload.file, report, upload.jobId).finally(() => {
        inFlight.current.delete(upload.key);
      });
    },
    dismiss: (key) => setUploads((list) => list.filter((u) => u.key !== key)),
  };
}
