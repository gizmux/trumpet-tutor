// Runs the Python pipeline (homr + Trumpet Tutor) in Pyodide. A module worker.
import { loadPyodide } from './vendor/pyodide/pyodide.mjs';

let ctrl, data, port, pyodide, pipeline;
const decoder = new TextDecoder();

// Blocking call into the ONNX worker, used by py/onnxruntime/__init__.py.
self.ortCall = (requestJson, buffers) => {
  const msg = JSON.parse(requestJson);
  const bufs = Array.from(buffers || [], b => b.slice());  // own copies to transfer
  Atomics.store(ctrl, 0, 0);
  port.postMessage({ msg, buffers: bufs }, bufs.map(b => b.buffer));
  if (Atomics.wait(ctrl, 0, 0, 600000) === 'timed-out') {
    throw new Error('the note reader stopped answering');
  }
  const headLen = ctrl[1], start = ctrl[2], payloadLen = ctrl[3];
  const header = decoder.decode(data.slice(0, headLen));
  const payload = data.slice(start, start + payloadLen);
  return [header, payload];
};
self.ortFree = (handle) => port.postMessage({ msg: { op: 'free', handles: [handle] } });

function progress(text) { self.postMessage({ type: 'progress', text }); }

async function start(init) {
  ctrl = new Int32Array(init.ctrl);
  data = new Uint8Array(init.data);
  port = init.port;
  progress('Starting the note reader');
  pyodide = await loadPyodide({ indexURL: new URL('vendor/pyodide/', self.location.href).href });
  await pyodide.loadPackage(['numpy', 'opencv-python', 'pillow', 'typing-extensions'], { messageCallback: () => {} });
  const zip = await (await fetch('py.zip')).arrayBuffer();
  pyodide.unpackArchive(zip, 'zip', { extractDir: '/home/pyodide/app' });
  pyodide.runPython(`import sys, warnings; sys.path.insert(0, '/home/pyodide/app'); warnings.simplefilter('ignore', SyntaxWarning)`);
  pipeline = pyodide.pyimport('pipeline');
  self.postMessage({ type: 'ready' });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') return await start(m);
    if (m.type === 'page') {
      const t0 = performance.now();
      const result = pipeline.read_page(new Uint8Array(m.bytes), m.page, m.mode, m.firstNumber);
      const pieces = result.toJs({ dict_converter: Object.fromEntries });
      result.destroy();
      self.postMessage({ type: 'page', id: m.id, pieces, seconds: (performance.now() - t0) / 1000 });
    }
  } catch (err) {
    const text = String(err && err.message || err);
    const noMusic = text.includes('NoMusicFound');
    console.error(text);
    self.postMessage({ type: 'error', id: m.id, noMusic, text: noMusic ? '' : text.split('\n').slice(-3).join(' ') });
  }
};
