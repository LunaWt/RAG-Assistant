import { useEffect, useState } from 'react';

/** Which screen the centre shows. It lives in the URL hash, so reload and Back keep it. */
export type Route =
  | { screen: 'chat'; sessionId: number | null }
  | { screen: 'files'; file: string | null; page: number }
  | { screen: 'sessions' };

export function filesHref(file?: string | null, page = 1): string {
  if (!file) return '#/files';
  const safePage = Number.isInteger(page) && page > 1 ? `&page=${page}` : '';
  return `#/files?file=${encodeURIComponent(file)}${safePage}`;
}

export function parseRoute(hash: string): Route {
  if (hash === '#/files') return { screen: 'files', file: null, page: 1 };
  if (hash.startsWith('#/files?')) {
    const params = new URLSearchParams(hash.slice('#/files?'.length));
    const file = params.get('file') || null;
    const rawPage = Number(params.get('page'));
    const page = file && Number.isInteger(rawPage) && rawPage >= 1 ? rawPage : 1;
    return { screen: 'files', file, page };
  }
  if (hash === '#/sessions') return { screen: 'sessions' };
  const chat = /^#\/chat\/(\d+)$/.exec(hash);
  return { screen: 'chat', sessionId: chat ? Number(chat[1]) : null };
}

/** The current route; a hash change re-renders, and the browser never asks the server. */
export function useRoute(): Route {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const onChange = () => setHash(window.location.hash);
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return parseRoute(hash);
}
