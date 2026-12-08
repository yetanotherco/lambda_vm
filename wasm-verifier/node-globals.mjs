// Web Worker API on Node's worker_threads, for wasm-bindgen-rayon's
// `startWorkers` (pkg-mt-web). Import this before the package.
//
// The package's worker script (snippets/.../workerHelpers.js) is not run:
// each worker runs node-mt.mjs, which initialises the module on the shared
// memory and enters the rayon pool itself.
import { Worker as NodeWorker, isMainThread } from 'node:worker_threads';

// workerHelpers.js registers a listener on `self` when it is imported; on
// Node it never fires (node-mt.mjs drives the worker instead).
globalThis.self ??= globalThis;
globalThis.addEventListener ??= () => {};
globalThis.removeEventListener ??= () => {};

const WORKER_SCRIPT = new URL('./node-mt.mjs', import.meta.url);

class WebWorkerOnNode {
  constructor(_url, _options) {
    this.worker = new NodeWorker(WORKER_SCRIPT, {
      workerData: { role: 'rayon' },
    });
    this.worker.unref();
    this.handlers = new Map();
  }
  postMessage(message) {
    this.worker.postMessage(message);
  }
  addEventListener(type, fn) {
    if (type !== 'message') return;
    const handler = (data) => fn({ data });
    this.handlers.set(fn, handler);
    this.worker.on('message', handler);
  }
  removeEventListener(type, fn) {
    const handler = this.handlers.get(fn);
    if (handler) {
      this.worker.off('message', handler);
      this.handlers.delete(fn);
    }
  }
  terminate() {
    return this.worker.terminate();
  }
}

if (isMainThread) {
  globalThis.Worker = WebWorkerOnNode;
}
