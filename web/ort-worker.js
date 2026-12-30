// Runs homr's ONNX models with onnxruntime-web for the Python worker.
// The Python worker sends requests through a MessagePort and then blocks on
// a SharedArrayBuffer until this worker writes the answer there.
importScripts('vendor/ort/ort.wasm.min.js');
ort.env.wasm.wasmPaths = new URL('vendor/ort/', self.location.href).href;
ort.env.wasm.numThreads = Math.max(1, Math.min(4, (self.navigator.hardwareConcurrency || 2) - 1));
ort.env.logLevel = 'error';

const TYPES = {
  float32: Float32Array, float16: Uint16Array, int64: BigInt64Array, int32: Int32Array,
  int8: Int8Array, uint8: Uint8Array, bool: Uint8Array,
};
const INLINE_LIMIT = 16384;  // outputs up to this size go straight back to Python

const sessions = new Map();   // model file name -> InferenceSession
const kept = new Map();       // handle -> Tensor kept for a later step
let nextHandle = 1;
let ctrl, data, encoder = new TextEncoder();

async function load(model) {
  if (!sessions.has(model)) {
    sessions.set(model, (async () => {
      const res = await fetch(new URL('models/' + model, self.location.href));
      if (!res.ok) throw new Error(`model ${model} is missing (HTTP ${res.status})`);
      const bytes = new Uint8Array(await res.arrayBuffer());
      return ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'], graphOptimizationLevel: 'all',
        enableCpuMemArena: false, enableMemPattern: false,  // keep memory low on phones
      });
    })());
  }
  return sessions.get(model);
}

function tensorBytes(t) {
  const d = t.data;
  return new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
}

// Answer layout in `data`: header JSON, padded to 8 bytes, then raw tensors.
function reply(header, tensors = []) {
  let offset = 0;
  const parts = [];
  for (const t of tensors) {
    const bytes = tensorBytes(t.tensor);
    t.info.offset = offset;
    t.info.bytes = bytes.byteLength;
    parts.push([offset, bytes]);
    offset += Math.ceil(bytes.byteLength / 8) * 8;
  }
  const head = encoder.encode(JSON.stringify(header));
  const start = Math.ceil(head.byteLength / 8) * 8;
  if (start + offset > data.byteLength) throw new Error(`answer too big (${start + offset} bytes)`);
  data.set(head, 0);
  for (const [o, bytes] of parts) data.set(bytes, start + o);
  Atomics.store(ctrl, 1, head.byteLength);
  Atomics.store(ctrl, 2, start);
  Atomics.store(ctrl, 3, offset);
  Atomics.store(ctrl, 0, 1);
  Atomics.notify(ctrl, 0);
}

function describe(name, tensor) {
  return { name, type: tensor.type, dims: Array.from(tensor.dims) };
}

async function handle(msg, buffers) {
  if (msg.op === 'load') {
    const s = await load(msg.model);
    return reply({ inputs: s.inputNames, outputs: s.outputNames });
  }
  if (msg.op === 'fetch') {
    const t = kept.get(msg.handle);
    if (!t) throw new Error('unknown tensor handle ' + msg.handle);
    const info = describe('', t);
    return reply({ outputs: [info] }, [{ info, tensor: t }]);
  }
  if (msg.op === 'run') {
    const s = await load(msg.model);
    const feeds = {};
    for (const inp of msg.inputs) {
      if (inp.handle !== undefined) {
        feeds[inp.name] = kept.get(inp.handle);
      } else {
        const buf = buffers[inp.buffer];
        const Arr = TYPES[inp.type];
        const copy = buf.slice().buffer;  // aligned copy
        feeds[inp.name] = new ort.Tensor(inp.type, new Arr(copy, 0, copy.byteLength / Arr.BYTES_PER_ELEMENT), inp.dims);
      }
    }
    const results = await s.run(feeds, msg.outputs);
    const outputs = [], inline = [];
    for (const name of msg.outputs) {
      const t = results[name];
      const info = describe(name, t);
      if (msg.keep && t.data.byteLength > INLINE_LIMIT) {
        info.handle = nextHandle++;
        kept.set(info.handle, t);
      } else {
        inline.push({ info, tensor: t });
      }
      outputs.push(info);
    }
    return reply({ outputs }, inline);
  }
  throw new Error('unknown request ' + msg.op);
}

self.onmessage = (e) => {
  if (e.data.type !== 'init') return;
  ctrl = new Int32Array(e.data.ctrl);
  data = new Uint8Array(e.data.data);
  const port = e.data.port;
  port.onmessage = async ({ data: { msg, buffers } }) => {
    if (msg.op === 'free') {
      for (const h of msg.handles) {
        const t = kept.get(h);
        kept.delete(h);
        if (t && t.dispose) try { t.dispose(); } catch {}
      }
      return;
    }
    try {
      await handle(msg, buffers);
    } catch (err) {
      try { reply({ error: String(err && err.message || err) }); } catch (e2) { console.error(e2); }
    }
  };
  // Load the models while the Python side starts up.
  for (const m of e.data.preload || []) load(m).catch(err => console.warn('preload failed', m, err));
};
