// Multi-threaded verification on Node (pkg-mt-web, wasm-bindgen-rayon on
// worker_threads). Reports time and peak memory.
//
//   node node-mt.mjs <threads> <vk.bin | guest.elf> <proof.bin>... [--report] [--repeat N]
//
// Each rayon worker is a worker_thread running this same file.
import './node-globals.mjs';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { isMainThread, parentPort } from 'node:worker_threads';
import * as pkg from './pkg-mt-web/lambda_vm_wasm_stark_verifier.js';

const STACK = Number(process.env.STACK_MIB || 8) << 20;

if (!isMainThread) {
  parentPort.once('message', ({ init, receiver }) => {
    pkg.initSync({ module: init.module_or_path, memory: init.memory, thread_stack_size: STACK });
    parentPort.postMessage({ type: 'wasm_bindgen_worker_ready' });
    pkg.wbg_rayon_start_worker(receiver);
  });
} else {
  Error.stackTraceLimit = 200;
  const here = path.dirname(fileURLToPath(import.meta.url));
  const args = process.argv.slice(2);
  const threads = Number(args[0]);
  const report = args.includes('--report');
  const ri = args.indexOf('--repeat');
  const repeat = ri >= 0 ? Number(args[ri + 1]) : 1;
  const files = args.slice(1).filter((a, i, all) => !a.startsWith('--') && all[i - 1] !== '--repeat');
  const vk = fs.readFileSync(files[0]);

  const bytes = fs.readFileSync(path.join(here, 'pkg-mt-web', 'lambda_vm_wasm_stark_verifier_bg.wasm'));
  pkg.initSync({ module: bytes, thread_stack_size: STACK });
  pkg.main();
  const t0 = performance.now();
  await pkg.initThreadPool(threads);
  console.log(`thread pool of ${threads} in ${((performance.now() - t0) / 1000).toFixed(3)} s`);

  for (const p of files.slice(1)) {
    const proof = fs.readFileSync(p);
    for (let r = 0; r < repeat; r++) {
      const t = performance.now();
      let verdict;
      try {
        verdict = report ? pkg.verify_stark_report(proof, vk) : pkg.verify_stark(proof, vk);
      } catch (e) {
        verdict = `THREW: ${e}`;
      }
      const secs = (performance.now() - t) / 1000;
      const mem = pkg.initSync().memory.buffer.byteLength / (1 << 20);
      const rss = process.resourceUsage().maxRSS / 1024;
      console.log(
        `threads ${threads} ${path.basename(p)}: ${secs.toFixed(3)} s, wasm memory ${mem.toFixed(0)} MiB, peak RSS ${rss.toFixed(0)} MiB, verdict ${verdict}`
      );
    }
  }
  process.exit(0);
}
