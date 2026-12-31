"""A stand-in for the `onnxruntime` package inside the browser.

Pyodide has no onnxruntime, so homr's model calls are forwarded to
onnxruntime-web running in another Web Worker (see ort-worker.js). That call
is asynchronous in JavaScript, but homr expects a blocking call, so the
Python worker waits on a SharedArrayBuffer until the answer is written
(js.ortCall in py-worker.js). Only the parts of the API homr uses are here.

Outputs stay inside the ONNX worker until .numpy() is called, so the
decoder's key/value cache is passed from one step to the next without being
copied into Python each time.
"""

import json
import os

import numpy as np

__version__ = "web"

import js  # provided by py-worker.js
from pyodide.ffi import to_js

_DTYPES = {
    "float32": np.float32, "float16": np.float16, "int64": np.int64, "int32": np.int32,
    "int8": np.int8, "uint8": np.uint8, "bool": np.bool_,
}


def _call(request: dict, buffers: list | None = None):
    header, payload = js.ortCall(json.dumps(request), to_js(buffers or []))
    header = json.loads(header)
    if "error" in header:
        raise RuntimeError("ONNX model error: " + header["error"])
    return header, payload


def _decode(info: dict, payload) -> np.ndarray:
    raw = payload.subarray(info["offset"], info["offset"] + info["bytes"]).to_bytes()
    return np.frombuffer(raw, dtype=_DTYPES[info["type"]]).reshape(info["dims"]).copy()


def _encode(name: str, arr: np.ndarray, request_inputs: list, buffers: list) -> None:
    arr = np.ascontiguousarray(arr)
    dtype = str(arr.dtype)
    if dtype not in _DTYPES:
        raise TypeError(f"Unsupported input type {dtype} for {name}")
    request_inputs.append({"name": name, "type": dtype, "dims": list(arr.shape), "buffer": len(buffers)})
    buffers.append(memoryview(arr.view(np.uint8).reshape(-1)) if arr.size else memoryview(b""))


class OrtValue:
    def __init__(self, array: np.ndarray | None = None, handle: int | None = None, info: dict | None = None):
        self._array = array
        self._handle = handle
        self._info = info

    @staticmethod
    def ortvalue_from_numpy(array, *args, **kwargs) -> "OrtValue":
        return OrtValue(array=np.asarray(array))

    def numpy(self) -> np.ndarray:
        if self._array is None:
            header, payload = _call({"op": "fetch", "handle": self._handle})
            self._array = _decode(header["outputs"][0], payload)
        return self._array

    def shape(self):
        return list(self._array.shape) if self._array is not None else self._info["dims"]

    def __del__(self):
        if self._handle is not None:
            try:
                js.ortFree(self._handle)
            except Exception:
                pass


class NodeArg:
    def __init__(self, name: str):
        self.name = name
        self.shape = None
        self.type = None


class SessionOptions:
    def __init__(self):
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.log_severity_level = 3
        self.graph_optimization_level = None
        self.enable_cpu_mem_arena = True


class GraphOptimizationLevel:
    ORT_DISABLE_ALL = 0
    ORT_ENABLE_BASIC = 1
    ORT_ENABLE_EXTENDED = 2
    ORT_ENABLE_ALL = 99


class RunOptions:
    pass


class InferenceSession:
    def __init__(self, path, sess_options=None, providers=None, provider_options=None, **kwargs):
        self._model = os.path.basename(str(path))
        header, _ = _call({"op": "load", "model": self._model})
        self._inputs = header["inputs"]
        self._outputs = header["outputs"]

    def get_inputs(self):
        return [NodeArg(n) for n in self._inputs]

    def get_outputs(self):
        return [NodeArg(n) for n in self._outputs]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def _run(self, output_names, feeds: dict, keep: bool):
        inputs, buffers = [], []
        for name, value in feeds.items():
            if isinstance(value, OrtValue) and value._array is None:
                inputs.append({"name": name, "handle": value._handle})
            else:
                _encode(name, value.numpy() if isinstance(value, OrtValue) else np.asarray(value), inputs, buffers)
        names = list(output_names) if output_names else list(self._outputs)
        header, payload = _call({"op": "run", "model": self._model, "inputs": inputs,
                                 "outputs": names, "keep": keep}, buffers)
        if keep:
            # Small outputs (the decoder's scores) come back at once; big ones
            # (its key/value cache) stay in the ONNX worker until asked for.
            return [OrtValue(handle=o["handle"], info=o) if "handle" in o else OrtValue(array=_decode(o, payload))
                    for o in header["outputs"]]
        return [_decode(o, payload) for o in header["outputs"]]

    def run(self, output_names, input_feed, run_options=None):
        return self._run(output_names, input_feed, keep=False)

    def io_binding(self) -> "IOBinding":
        return IOBinding(self)

    def run_with_iobinding(self, iobinding: "IOBinding", run_options=None) -> None:
        iobinding._results = self._run(iobinding._output_names, iobinding._inputs, keep=True)


class IOBinding:
    def __init__(self, session: InferenceSession):
        self._session = session
        self._inputs: dict = {}
        self._output_names: list[str] = []
        self._results: list[OrtValue] = []

    def bind_cpu_input(self, name, array):
        self._inputs[name] = np.asarray(array)

    def bind_ortvalue_input(self, name, value):
        self._inputs[name] = value

    def bind_input(self, name, device_type, device_id, element_type, shape, buffer_ptr):
        raise NotImplementedError("bind_input with raw pointers is not supported in the browser")

    def bind_output(self, name, *args, **kwargs):
        if name not in self._output_names:
            self._output_names.append(name)

    def get_outputs(self) -> list[OrtValue]:
        return self._results

    def copy_outputs_to_cpu(self):
        return [o.numpy() for o in self._results]

    def clear_binding_inputs(self):
        self._inputs = {}

    def clear_binding_outputs(self):
        self._output_names = []


def get_available_providers():
    return ["CPUExecutionProvider"]


def get_device():
    return "CPU"


def set_default_logger_severity(level):
    pass


def preload_dlls(*args, **kwargs):
    pass
