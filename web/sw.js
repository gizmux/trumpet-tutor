// Service worker: serves the app from the on-device cache so it works with
// no internet, and adds the cross-origin isolation headers that the note
// reader needs for shared memory (GitHub Pages can't send them itself).
const CACHE = 'trumpet-tutor-files';
const SHELL = new Set(['', 'index.html', 'app.js', 'assets.json', 'manifest.webmanifest', 'chart.json']);

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));

function isolate(res) {
  if (!res || res.status === 0 || res.type === 'opaque') return res;
  const headers = new Headers(res.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  headers.delete('x-hash');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

async function fromCache(request, path) {
  const cache = await caches.open(CACHE);
  return (await cache.match(request, { ignoreSearch: true })) ||
         (path !== null ? await cache.match(new URL(path, self.registration.scope).href) : undefined);
}

async function networkFirst(request, path) {
  try {
    const res = await Promise.race([
      fetch(request),
      new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), 5000)),
    ]);
    if (res.ok) return res;
    return (await fromCache(request, path)) || res;
  } catch (err) {
    const hit = await fromCache(request, path);
    if (hit) return hit;
    throw err;
  }
}

self.addEventListener('fetch', e => {
  const req = e.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin) return;
  const path = url.pathname.startsWith(new URL(self.registration.scope).pathname)
    ? url.pathname.slice(new URL(self.registration.scope).pathname.length) : null;
  e.respondWith((async () => {
    if (url.searchParams.has('v')) return isolate(await fetch(req));   // download of a new file
    if (req.mode === 'navigate' || SHELL.has(path)) {
      return isolate(await networkFirst(req, req.mode === 'navigate' ? 'index.html' : path));
    }
    const hit = await fromCache(req, null);
    return isolate(hit || await fetch(req));
  })());
});
