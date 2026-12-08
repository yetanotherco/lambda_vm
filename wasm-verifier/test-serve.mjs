// Static server for the browser smoke test, with the cross-origin isolation
// headers wasm threads need (COOP same-origin, COEP require-corp).
//
//   DATA_DIR=<dir with proof + vk> node test-serve.mjs [port]
//   open http://localhost:8080/test-browser.html?mode=mt&threads=4&proof=<file>&vk=<file>
//
// /data/<name> serves DATA_DIR/<name>. A page POSTs its result to /result;
// the server prints it (and exits after EXIT_AFTER results, when set).
// A request for a directory serves its package.json's "main" (what a bundler
// resolves wasm-bindgen-rayon's `import('../../..')` to).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const port = Number(process.argv[2] || process.env.PORT || 8080);
const dataDir = process.env.DATA_DIR || path.join(here, 'data');
const exitAfter = Number(process.env.EXIT_AFTER || 0);
let results = 0;

const types = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.bin': 'application/octet-stream',
};

function resolve(url) {
  const p = decodeURIComponent(new URL(url, 'http://x').pathname);
  if (p.startsWith('/data/')) return path.join(dataDir, path.basename(p));
  let file = path.join(here, path.normalize(p));
  if (!file.startsWith(here)) return null;
  if (fs.existsSync(file) && fs.statSync(file).isDirectory()) {
    const manifest = path.join(file, 'package.json');
    if (!fs.existsSync(manifest)) return null;
    file = path.join(file, JSON.parse(fs.readFileSync(manifest, 'utf8')).main);
  }
  return file;
}

http
  .createServer((req, res) => {
    const headers = {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cache-Control': 'no-store',
    };
    if (req.method === 'POST' && req.url === '/result') {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        console.log(`RESULT ${body}`);
        res.writeHead(204, headers).end();
        if (exitAfter && ++results >= exitAfter) setTimeout(() => process.exit(0), 100);
      });
      return;
    }
    const file = resolve(req.url);
    if (!file || !fs.existsSync(file)) {
      res.writeHead(404, headers).end('not found');
      return;
    }
    headers['Content-Type'] = types[path.extname(file)] || 'application/octet-stream';
    res.writeHead(200, headers);
    fs.createReadStream(file).pipe(res);
  })
  .listen(port, () => console.log(`serving ${here} on http://localhost:${port} (data: ${dataDir})`));
