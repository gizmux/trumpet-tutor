// Trumpet Tutor, offline edition: everything runs on this device.
//   py-worker.js   Python (Pyodide): homr reads the notes, then fingerings etc.
//   ort-worker.js  onnxruntime-web: runs homr's neural networks for it
//   this file      UI, PDF pages (pdf.js), drawing the score (Verovio)
const $ = id => document.getElementById(id);
const FILES_CACHE = 'trumpet-tutor-files';
const MAX_SIDE = 3000;  // larger images are scaled down (homr works at 1920 px wide)

let chosen = null;
let manifest = null;

// ---------- offline support ----------

async function setUpServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  await navigator.serviceWorker.register('sw.js');
  if (self.crossOriginIsolated) {
    sessionStorage.removeItem('tt-reloaded');
    return;
  }
  // The service worker adds the headers that let the note reader share
  // memory between its workers; they only apply once it controls the page.
  await navigator.serviceWorker.ready;
  if (!sessionStorage.getItem('tt-reloaded')) {
    sessionStorage.setItem('tt-reloaded', '1');
    location.reload();
    await new Promise(() => {});
  }
}

const isStandalone = () => window.matchMedia('(display-mode: standalone)').matches || navigator.standalone === true;
const isIOS = () => /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
const mb = bytes => Math.round(bytes / 1e6);

function offlineStatus(text, cls = 'status', fraction = null) {
  $('offlineText').className = cls;
  $('offlineText').innerHTML = text;
  $('offlineBar').hidden = fraction === null;
  if (fraction !== null) $('offlineBar').firstElementChild.style.width = (fraction * 100).toFixed(1) + '%';
}

// Download every file the app needs into the cache, with a progress bar.
// Files whose content hash hasn't changed since the last visit are kept.
async function makeAvailableOffline() {
  $('installHelp').hidden = !(isIOS() && !isStandalone());
  try {
    manifest = await (await fetch('assets.json', { cache: 'no-store' })).json();
  } catch {
    offlineStatus('You are offline and this app was not saved on this device yet. Connect to the internet once to set it up.', 'error');
    return false;
  }
  const cache = await caches.open(FILES_CACHE);
  const total = manifest.files.reduce((s, f) => s + f.size, 0);
  let done = 0;
  const missing = [];
  for (const f of manifest.files) {
    const hit = await cache.match(f.path);
    if (hit && hit.headers.get('x-hash') === f.hash) done += f.size;
    else missing.push(f);
  }
  if (missing.length && navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
  const show = () => offlineStatus(`Saving the app on this device for offline use: ${mb(done)} of ${mb(total)} MB. Keep this screen open.`, 'status', done / total);
  try {
    for (const f of missing) {
      show();
      const res = await fetch(f.path + '?v=' + f.hash, { cache: 'no-store' });
      if (!res.ok) throw new Error(`${f.path}: HTTP ${res.status}`);
      const reader = res.body.getReader();
      const chunks = [];
      let got = 0;
      for (;;) {
        const { done: end, value } = await reader.read();
        if (end) break;
        chunks.push(value);
        got += value.byteLength;
        done += value.byteLength;
        if (chunks.length % 64 === 0) show();
      }
      done += f.size - got;
      const headers = { 'content-type': res.headers.get('content-type') || 'application/octet-stream', 'x-hash': f.hash };
      await cache.put(f.path, new Response(new Blob(chunks), { headers }));
    }
  } catch (err) {
    offlineStatus(`Couldn't finish saving the app for offline use (${err.message}). It will carry on next time you open it with internet.`, 'error');
    return false;
  }
  // Drop files that are no longer part of the app.
  // Keep the list itself too, so the app knows it's complete when offline.
  await cache.put('assets.json', new Response(JSON.stringify(manifest), { headers: { 'content-type': 'application/json' } }));
  const wanted = new Set(manifest.files.map(f => new URL(f.path, location.href).href));
  wanted.add(new URL('assets.json', location.href).href);
  for (const req of await cache.keys()) if (!wanted.has(req.url)) await cache.delete(req);
  const where = isStandalone() || !isIOS() ? '' : ' Add it to your Home Screen to use it like an app.';
  offlineStatus(`<span class="ok">✓ Ready to use offline.</span> Your music is read on this device and never uploaded.${where}`);
  return true;
}

// ---------- the note reader (two workers) ----------

let engine = null;
let jobs = new Map(), nextJob = 1;

function startEngine() {
  if (engine) return engine;
  engine = new Promise((resolve, reject) => {
    if (!self.crossOriginIsolated) {
      reject(new Error('This browser blocked the shared memory the note reader needs. Close and reopen the app; if that doesn\'t help, use Safari or Chrome.'));
      return;
    }
    const ctrl = new SharedArrayBuffer(16);
    const data = new SharedArrayBuffer(16 * 1024 * 1024);
    const channel = new MessageChannel();
    const ortWorker = new Worker('ort-worker.js');
    ortWorker.postMessage({ type: 'init', ctrl, data, port: channel.port1, preload: manifest ? manifest.models : [] }, [channel.port1]);
    const py = new Worker('py-worker.js', { type: 'module' });
    py.onmessage = ({ data: m }) => {
      if (m.type === 'ready') resolve(py);
      else if (m.type === 'progress') $('status').textContent = m.text + '…';
      else if (m.type === 'error' && m.id === undefined) reject(new Error(m.text));
      else if (jobs.has(m.id)) {
        const job = jobs.get(m.id);
        jobs.delete(m.id);
        if (m.type === 'page') job.resolve(m);
        else job.reject(m);
      }
    };
    py.onerror = e => reject(new Error('The note reader failed to start: ' + (e.message || 'unknown error')));
    py.postMessage({ type: 'init', ctrl, data, port: channel.port2 }, [channel.port2]);
  });
  engine.catch(() => { engine = null; });
  return engine;
}

async function readPage(bytes, page, mode, firstNumber) {
  const py = await startEngine();
  const id = nextJob++;
  return new Promise((resolve, reject) => {
    jobs.set(id, { resolve, reject });
    py.postMessage({ type: 'page', id, bytes, page, mode, firstNumber }, [bytes.buffer]);
  });
}

// ---------- turning the file into page images ----------

async function canvasBytes(canvas) {
  const blob = await new Promise(r => canvas.toBlob(r, 'image/png'));
  return new Uint8Array(await blob.arrayBuffer());
}

async function pageImages(file) {
  if (file.type === 'application/pdf' || /\.pdf$/i.test(file.name)) {
    const pdfjs = await import('./vendor/pdfjs/pdf.min.mjs');
    pdfjs.GlobalWorkerOptions.workerSrc = 'vendor/pdfjs/pdf.worker.min.mjs';
    const pdf = await pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise;
    const pages = [];
    for (let n = 1; n <= pdf.numPages; n++) {
      const page = await pdf.getPage(n);
      const base = page.getViewport({ scale: 1 });
      const scale = Math.min(300 / 72, MAX_SIDE / Math.max(base.width, base.height));
      const viewport = page.getViewport({ scale });
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(viewport.width);
      canvas.height = Math.round(viewport.height);
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      await page.render({ canvasContext: ctx, viewport }).promise;
      pages.push(() => canvasBytes(canvas));
    }
    return pages;
  }
  // Photos: let the browser decode (HEIC included) and turn them upright.
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close && bitmap.close();
  return [() => canvasBytes(canvas)];
}

// ---------- drawing scores with Verovio ----------

let verovioReady = null;
function loadVerovio() {
  if (!verovioReady) {
    verovioReady = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = 'vendor/verovio/verovio-toolkit-wasm.js';
      s.onload = () => verovio.module.onRuntimeInitialized = resolve;
      s.onerror = () => reject(new Error('Could not load the score engraver'));
      document.head.appendChild(s);
    });
  }
  return verovioReady;
}

async function renderSvg(xml) {
  await loadVerovio();
  const tk = new verovio.toolkit();
  tk.setOptions({
    pageWidth: 2800,
    scale: 40,
    adjustPageHeight: true,
    footer: 'none',
    spacingNonLinear: 0.7,
    spacingLinear: 0.35,
    svgViewBox: true,
    breaks: 'encoded',  // keep the original's line breaks
  });
  tk.loadData(xml);
  const pages = [];
  for (let p = 1; p <= tk.getPageCount(); p++) pages.push(tk.renderToSVG(p));
  tk.destroy && tk.destroy();
  return pages;
}

// ---------- UI ----------

function choose(file) {
  if (!file) return;
  chosen = file;
  $('go').disabled = false;
  $('dropText').innerHTML = `<b>${escapeHtml(file.name)}</b><br><span class="status">Tap to pick a different one</span>`;
  if (file.type.startsWith('image/')) {
    $('preview').src = URL.createObjectURL(file);
    $('preview').hidden = false;
  } else {
    $('preview').hidden = true;
  }
}

$('file').addEventListener('change', e => choose(e.target.files[0]));
const drop = $('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); choose(e.dataTransfer.files[0]); });

$('go').addEventListener('click', async () => {
  $('go').disabled = true;
  $('status').className = 'status';
  $('results').innerHTML = '';
  let wakeLock = null;
  try { wakeLock = await navigator.wakeLock?.request('screen'); } catch {}
  const started = Date.now();
  let label = 'Getting ready';
  const tick = setInterval(() => {
    $('status').textContent = `${label}… ${Math.round((Date.now() - started) / 1000)} s. Keep the app open; this can take a minute or two per page.`;
  }, 1000);
  try {
    const mode = $('mode').value;
    const pages = await pageImages(chosen);
    const pieces = [];
    for (let n = 0; n < pages.length; n++) {
      label = 'Starting the note reader';
      await startEngine();
      label = pages.length > 1 ? `Reading page ${n + 1} of ${pages.length}` : 'Reading the notes';
      let result;
      try {
        result = await readPage(await pages[n](), n + 1, mode, pieces.length + 1);
      } catch (m) {
        if (m.noMusic) {
          if (pages.length === 1) throw new Error("Couldn't find any music staves in that image. Try a sharper, straighter photo with the page filling the frame.");
          continue;
        }
        throw m instanceof Error ? m : new Error('Something went wrong while reading the notes: ' + m.text);
      }
      label = 'Drawing the score';
      for (const piece of result.pieces) {
        piece.svg = await renderSvg(piece.musicxml);
        pieces.push(piece);
      }
      console.log(`page ${n + 1}: ${result.seconds.toFixed(1)} s`);
    }
    if (!pieces.length) throw new Error("Couldn't find any music staves in that file.");
    showResults(pieces);
    try { localStorage.setItem('tt-last', JSON.stringify(pieces.map(({ svg, ...p }) => p))); } catch {}
    clearInterval(tick);
    $('status').textContent = `Done in ${Math.round((Date.now() - started) / 1000)} s.`;
  } catch (err) {
    clearInterval(tick);
    console.error(err);
    $('status').className = 'error';
    $('status').textContent = err.message || String(err);
  } finally {
    $('go').disabled = false;
    try { wakeLock && wakeLock.release(); } catch {}
  }
});

function showResults(pieces) {
  $('results').innerHTML = '';
  // With several pieces, let the reader pick which ones to show and print.
  if (pieces.length > 1) {
    const picker = document.createElement('div');
    picker.className = 'card no-print';
    picker.innerHTML = `<b>${pieces.length} pieces found.</b> Choose which to show and print:
      <div class="row">${pieces.map((p, i) =>
        `<label class="pick"><input type="checkbox" data-piece="${i}" checked> ${escapeHtml(p.title)}</label>`).join('')}</div>`;
    picker.addEventListener('change', e => {
      const box = e.target.closest('input[data-piece]');
      if (box) $('piece-' + box.dataset.piece).hidden = !box.checked;
    });
    $('results').appendChild(picker);
  }
  pieces.forEach((piece, i) => {
    const card = document.createElement('div');
    card.className = 'card piece';
    card.id = 'piece-' + i;
    const out = piece.notes.filter(n => !n.in_range);
    const warn = out.length
      ? `<p class="warn">${out.length} note(s) are outside the normal trumpet range and are marked “?”: ${out.map(n => n.note + ' (bar ' + n.measure + ')').join(', ')}.</p>`
      : '';
    const blob = new Blob([piece.musicxml], { type: 'application/vnd.recordare.musicxml+xml' });
    const filename = piece.title.replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'fingerings';
    card.innerHTML = `
      <div class="score">${piece.svg.join('')}</div>
      ${warn}
      <div class="row no-print">
        <span class="status">${piece.notes.length} notes found. Check them against your original; photo reading can make mistakes.</span>
        <a download="${filename}.musicxml" href="${URL.createObjectURL(blob)}"><button>Download MusicXML</button></a>
        <button data-print="${i}">Print this piece</button>
      </div>`;
    card.querySelector('[data-print]').addEventListener('click', e => printPiece(card, piece, e.currentTarget));
    $('results').appendChild(card);
  });
}

// Print one piece. A Home Screen app on iPhone can't open the print dialog
// (window.print() does nothing there), so it makes a PDF instead and opens
// the share sheet, which has Print, Save to Files, AirDrop and so on.
async function printPiece(card, piece, button) {
  if (!(isIOS() && isStandalone()) && typeof window.print === 'function') return printOnly(card);
  const label = 'Print this piece';
  try {
    if (!button.pdfFile) {
      button.disabled = true;
      button.textContent = 'Making a PDF…';
      const name = (piece.title.replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'fingerings') + '.pdf';
      button.pdfFile = new File([await piecePdf(piece)], name, { type: 'application/pdf' });
    }
    await sharePdf(button.pdfFile, piece.title);
    button.textContent = label;
  } catch (err) {
    if (err && err.name === 'AbortError') {            // closed the share sheet
      button.textContent = label;
    } else if (err && err.name === 'NotAllowedError') { // making the PDF took too long after the tap
      button.textContent = 'PDF ready: tap to print';
    } else {
      console.error(err);
      button.textContent = label;
      $('status').className = 'error';
      $('status').textContent = "Couldn't make the PDF for printing: " + (err.message || err);
    }
  } finally {
    button.disabled = false;
  }
}

async function sharePdf(file, title) {
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    return navigator.share({ files: [file], title });
  }
  // No share sheet: open the PDF, the browser's PDF viewer can print it.
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = file.name;
  a.click();
}

let jsPdfReady = null;
function loadJsPdf() {
  if (!jsPdfReady) {
    jsPdfReady = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = 'vendor/jspdf/jspdf.umd.min.js';
      s.onload = () => resolve(window.jspdf.jsPDF);
      s.onerror = () => reject(new Error('could not load the PDF maker'));
      document.head.appendChild(s);
    });
  }
  return jsPdfReady;
}

// Draw one of Verovio's SVG pages onto a white canvas, `width` pixels wide.
async function svgToJpeg(svg, width) {
  const doc = new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement;
  const box = (doc.getAttribute('viewBox') || '').split(/[ ,]+/).map(Number);
  const ratio = box.length === 4 && box[2] > 0 ? box[3] / box[2] : 1;
  const height = Math.round(width * ratio);
  doc.setAttribute('width', width);
  doc.setAttribute('height', height);
  const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(doc)], { type: 'image/svg+xml' }));
  try {
    const img = new Image();
    await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = () => reject(new Error('could not draw the score')); img.src = url; });
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);
    return { data: canvas.toDataURL('image/jpeg', 0.92), ratio };
  } finally {
    URL.revokeObjectURL(url);
  }
}

// An A4 PDF of one piece: its score pages one under another, at 300 dpi.
async function piecePdf(piece) {
  const jsPDF = await loadJsPdf();
  const pdf = new jsPDF({ unit: 'mm', format: 'a4', compress: true });
  const margin = 12, width = 210 - 2 * margin, bottom = 297 - margin;
  let y = margin;
  for (const svg of piece.svg) {
    const { data, ratio } = await svgToJpeg(svg, 2200);
    let w = width, h = width * ratio;
    if (h > bottom - margin) { h = bottom - margin; w = h / ratio; }  // a very tall page: shrink to fit
    if (y > margin && y + h > bottom) { pdf.addPage(); y = margin; }
    pdf.addImage(data, 'JPEG', margin, y, w, h);
    y += h + 4;
  }
  return pdf.output('blob');
}

// Print a single piece by briefly hiding the others.
function printOnly(card) {
  const hidden = [...document.querySelectorAll('.piece')].filter(c => c !== card && !c.hidden);
  hidden.forEach(c => c.hidden = true);
  window.print();
  hidden.forEach(c => c.hidden = false);
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

// Fingering chart: each note's name, where it sits on the staff, and its valves.
const pretty = name => name.replace('#', '♯').replace(/([A-G])b/, '$1♭');
fetch('chart.json').then(r => r.json()).then(chart => {
  $('legend').innerHTML = chart.map(c =>
    `<div${c.names.length > 1 ? ' class="pair"' : ''}><span>${c.names.map(pretty).join(' / ')}</span><div class="staff">${c.svg}</div><b>${c.fingering}</b></div>`).join('');
}).catch(() => { $('legend').textContent = 'The fingering chart could not be loaded.'; });

// Show the last result again when the app is reopened.
async function restoreLast() {
  let last = null;
  try { last = JSON.parse(localStorage.getItem('tt-last') || 'null'); } catch {}
  if (!last || !last.length) return;
  try {
    for (const piece of last) piece.svg = await renderSvg(piece.musicxml);
    showResults(last);
    $('status').textContent = 'Showing your last result.';
  } catch (err) { console.warn('Could not show the last result', err); }
}

(async () => {
  await setUpServiceWorker();
  const ready = await makeAvailableOffline();
  if (ready || manifest) restoreLast();
})();
