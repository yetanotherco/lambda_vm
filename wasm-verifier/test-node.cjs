// Verify proofs with the Node build (pkg-node, single-threaded) and report
// time and peak memory.
//
//   node test-node.cjs <vk.bin | guest.elf> <proof.bin>... [--report] [--make-vk out.bin]
//
// Peak memory: the wasm linear memory's final size (it only grows) and the
// process's peak RSS (process.resourceUsage().maxRSS).
Error.stackTraceLimit = 200;
const fs = require('fs');
const path = require('path');

const args = process.argv.slice(2);
const pkg = process.env.PKG || path.join(__dirname, 'pkg-node');
const wasm = require(path.join(pkg, 'lambda_vm_wasm_stark_verifier.js'));
wasm.main();

const report = args.includes('--report');
const mk = args.indexOf('--make-vk');
let vk = fs.readFileSync(args[0]);
if (mk >= 0) {
  const t = performance.now();
  vk = wasm.make_vk(vk);
  fs.writeFileSync(args[mk + 1], vk);
  console.log(`make_vk: ${vk.length} bytes in ${((performance.now() - t) / 1000).toFixed(3)} s -> ${args[mk + 1]}`);
}
const ri = args.indexOf('--repeat');
const repeat = ri >= 0 ? Number(args[ri + 1]) : 1;
// Positional arguments after the vk: the proofs (flag values excluded).
const values = new Set([mk + 1, ri + 1].filter((i) => i > 0));
const proofs = args.slice(1).filter((a, i) => !a.startsWith('--') && !values.has(i + 1));

console.log(`vk ${vk.length} bytes, elf blake3 ${wasm.vk_elf_blake3(vk)}`);
for (const p of proofs) for (let r = 0; r < repeat; r++) {
  const proof = fs.readFileSync(p);
  const t = performance.now();
  let verdict;
  try {
    verdict = report ? wasm.verify_stark_report(proof, vk) : wasm.verify_stark(proof, vk);
  } catch (e) {
    verdict = `THREW: ${e}`;
  }
  const secs = (performance.now() - t) / 1000;
  const mem = wasm.__wasm.memory.buffer.byteLength / (1 << 20);
  const rss = process.resourceUsage().maxRSS / 1024;
  console.log(`${path.basename(p)}: ${secs.toFixed(3)} s, wasm memory ${mem.toFixed(0)} MiB, peak RSS ${rss.toFixed(0)} MiB, verdict ${verdict}`);
}
