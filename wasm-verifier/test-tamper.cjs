// Refusal checks: a changed proof byte, a changed ELF, a changed verifier
// key root must not verify.
//
//   node test-tamper.cjs <vk.bin> <proof.bin>
const fs = require('fs');
const path = require('path');
const pkg = process.env.PKG || path.join(__dirname, 'pkg-node');
const wasm = require(path.join(pkg, 'lambda_vm_wasm_stark_verifier.js'));
wasm.main();

const vk = fs.readFileSync(process.argv[2]);
const proof = fs.readFileSync(process.argv[3]);
let failures = 0;

function expectRefused(name, p, k) {
  let verdict;
  try {
    verdict = wasm.verify_stark(p, k);
  } catch (e) {
    verdict = `threw (${String(e).slice(0, 120)})`;
  }
  const ok = verdict !== true;
  if (!ok) failures++;
  console.log(`${ok ? 'REFUSED' : 'ACCEPTED (BAD)'}: ${name}: ${verdict}`);
}

const flip = (buf, at) => {
  const out = Buffer.from(buf);
  out[at] ^= 1;
  return out;
};

expectRefused('last proof byte', flip(proof, proof.length - 1), vk);
expectRefused('middle proof byte', flip(proof, proof.length >> 1), vk);
expectRefused('public output byte', flip(proof, 64), vk);
// The ELF starts at offset 12 in the container; flip a byte deep in it.
expectRefused('ELF byte (key digest mismatch)', proof, flip(vk, 12 + 4096));
// The key's last root byte (the container ends with the key).
expectRefused('verifier key root', proof, flip(vk, vk.length - 1));
const t = performance.now();
const good = wasm.verify_stark(proof, vk);
console.log(`untouched: ${good} in ${((performance.now() - t) / 1000).toFixed(3)} s`);
if (good !== true) failures++;
console.log(failures === 0 ? 'VERDICT: PASS' : `VERDICT: FAIL (${failures})`);
process.exit(failures === 0 ? 0 : 1);
