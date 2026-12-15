// Rendered documents, model output and tool hits share the same navigation policy.
// Do not resolve relative targets against the application's own origin.
export function webUrl(value: unknown): URL | null {
  if (typeof value !== 'string' || !/^https?:\/\//i.test(value)) return null;
  try {
    const url = new URL(value);
    return url.hostname && !url.username && !url.password ? url : null;
  } catch {
    return null;
  }
}
