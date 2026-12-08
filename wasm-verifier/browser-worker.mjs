// The threads build in a dedicated worker: init, the rayon pool, two
// verifications of the same proof.
import init, { initThreadPool, main, verify_stark } from './pkg-mt-web/lambda_vm_wasm_stark_verifier.js';

self.onmessage = async ({ data: { threads, proof, vk } }) => {
  const wasm = await init();
  main();
  const t0 = performance.now();
  await initThreadPool(threads);
  const poolSecs = (performance.now() - t0) / 1000;
  const runs = [];
  for (let i = 0; i < 2; i++) {
    const t = performance.now();
    let valid, error;
    try {
      valid = verify_stark(proof, vk);
    } catch (e) {
      error = String(e);
    }
    runs.push({ valid, error, secs: (performance.now() - t) / 1000 });
  }
  const memMiB = Math.round(wasm.memory.buffer.byteLength / 2 ** 20);
  self.postMessage({ threads, poolSecs, memMiB, runs });
};
