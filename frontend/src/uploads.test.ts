import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { JobInfo } from './api';
import { runUpload, type UploadPatch } from './uploads';

const job = (change: Partial<JobInfo>): JobInfo => ({
  job_id: 'j1',
  filename: 'paper.pdf',
  status: 'running',
  stage: 'parsing',
  progress: 10,
  pages: 4,
  failed_pages: 0,
  chunks: 0,
  error: null,
  ...change,
});

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const accepted = () => json(202, { job_id: 'j1', filename: 'paper.pdf', status: 'pending' });

/** The server: answers the upload, then each poll of /jobs/j1 with the next scripted answer. */
function serve(upload: Response, polls: Response[]): string[] {
  const requests: string[] = [];
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    requests.push(`${init?.method ?? 'GET'} ${url}`);
    if (url === '/api/upload-document') return upload;
    const next = polls.shift();
    if (!next) throw new Error('polled after the script ended');
    return next;
  });
  return requests;
}

/** Runs one upload to its end; `row` is every reported change folded, as the screen holds it. */
async function run(upload: Response, polls: Response[], jobId: string | null = null) {
  const requests = serve(upload, polls);
  const reports: UploadPatch[] = [];
  const file = new File(['%PDF'], 'paper.pdf');
  const finished = runUpload(file, (patch) => reports.push(patch), jobId);
  await vi.runAllTimersAsync();
  await finished;
  return { requests, reports, row: Object.assign({}, ...reports) as UploadPatch };
}

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('runUpload', () => {
  it('follows the job through its stages to done and keeps the failed-page count', async () => {
    const { reports, row } = await run(accepted(), [
      json(200, job({ stage: 'parsing', progress: 20 })),
      json(200, job({ stage: 'embedding', progress: 70 })),
      json(200, job({ status: 'done', stage: 'done', progress: 100, failed_pages: 2, chunks: 12 })),
    ]);
    expect(reports.flatMap((r) => (r.job ? [r.job.progress] : []))).toEqual([20, 70, 100]);
    expect(row.phase).toBe('done');
    expect(row.job?.failed_pages).toBe(2);
    expect(row.job?.chunks).toBe(12);
  });

  it("fails the row with the server's reason when indexing fails", async () => {
    const { row } = await run(accepted(), [
      json(200, job({})),
      json(200, job({ status: 'error', stage: 'failed', error: 'No text extracted' })),
    ]);
    expect(row.phase).toBe('failed');
    expect(row.error).toBe('No text extracted');
    expect(row.jobId).toBeNull();
  });

  it('survives a dropped poll and keeps following the job', async () => {
    const { row } = await run(accepted(), [
      json(502, {}),
      json(200, job({ status: 'done', stage: 'done', progress: 100, chunks: 3 })),
    ]);
    expect(row.phase).toBe('done');
  });

  it('after the polls give up, ↻ follows the same job and does not send the file again', async () => {
    const lost = await run(accepted(), Array.from({ length: 5 }, () => json(502, {})));
    expect(lost.row.phase).toBe('failed');
    expect(lost.row.jobId).toBe('j1');

    const resumed = await run(accepted(), [json(200, job({ status: 'done', stage: 'done' }))], 'j1');
    expect(resumed.row.phase).toBe('done');
    expect(resumed.requests).toEqual(['GET /api/jobs/j1']);
  });

  it('fails at once when the server no longer knows the job', async () => {
    const { requests, row } = await run(accepted(), [json(404, { detail: 'Job not found: j1' })]);
    expect(row.phase).toBe('failed');
    expect(row.error).toBe('The server no longer knows this job');
    expect(row.jobId).toBeNull();
    expect(requests).toEqual(['POST /api/upload-document', 'GET /api/jobs/j1']);
  });

  it("fails a refused upload with the server's detail and never polls", async () => {
    const { requests, row } = await run(json(422, { detail: 'Unsupported file type' }), []);
    expect(row.phase).toBe('failed');
    expect(row.error).toBe('Unsupported file type');
    expect(requests).toEqual(['POST /api/upload-document']);
  });
});
