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
// PKG_MT: another threads package directory (diagnostic builds).
const pkgDir = process.env.PKG_MT || './pkg-mt-web';
const pkg = await import(`${pkgDir}/lambda_vm_wasm_stark_verifier.js`);

const STACK = Number(process.env.STACK_MIB || 8) << 20;

if (!isMainThread) {
  parentPort.once('message', ({ init, receiver }) => {
    const wasm = pkg.initSync({ module: init.module_or_path, memory: init.memory, thread_stack_size: STACK });
    if (process.env.STACK_PAINT) {
      // Paint this worker's stack (all but its top 4 KiB) so the main
      // thread can read how deep it went.
      const base = wasm.__stack_alloc.value;
      new Uint8Array(init.memory.buffer, base, STACK - 4096).fill(0xa5);
      parentPort.postMessage({ type: 'stack', base });
    }
    parentPort.postMessage({ type: 'wasm_bindgen_worker_ready' });
    try {
      pkg.wbg_rayon_start_worker(receiver);
    } catch (e) {
      // The main thread may be blocked waiting on this worker: write now.
      fs.writeSync(2, `rayon worker died: ${e}\n${e?.stack ?? ''}\n`);
      process.exit(70);
    }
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

  const bytes = fs.readFileSync(path.join(here, pkgDir, 'lambda_vm_wasm_stark_verifier_bg.wasm'));
  pkg.initSync({ module: bytes, thread_stack_size: STACK });
  pkg.main();
  if (process.env.SERIAL_SPAWNS) pkg.set_pool_spawns(false);
  if (process.env.POOL_FILTER) pkg.set_pool_filter(process.env.POOL_FILTER);
  const t0 = performance.now();
  const stacks = [];
  if (process.env.STACK_PAINT) {
    const Base = globalThis.Worker;
    globalThis.Worker = class extends Base {
      constructor(...a) {
        super(...a);
        this.worker.on('message', (m) => m?.type === 'stack' && stacks.push(m.base));
      }
    };
  }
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
      if (process.env.STACK_PAINT) {
        const mem = new Uint8Array(pkg.initSync().memory.buffer);
        const depths = stacks.map((base) => {
          let i = base;
          while (i < base + STACK && mem[i] === 0xa5) i++;
          return ((base + STACK - i) / 1024).toFixed(0);
        });
        console.log(`worker stack depth KiB (of ${STACK >> 10}): ${depths.join(' ')}`);
      }
      console.log(
        `threads ${threads} ${path.basename(p)}: ${secs.toFixed(3)} s, wasm memory ${mem.toFixed(0)} MiB, peak RSS ${rss.toFixed(0)} MiB, verdict ${verdict}`
      );
    }
  }
  if (process.env.POOL_SITES) console.log(`pooled scopes: ${pkg.pool_sites()}`);
  process.exit(0);
}
