// Smoke-test: render every math span in FINAL_MANUSCRIPT.md with KaTeX.
// Fails loudly rather than silently degrading unsupported macros.
const fs = require('fs');
const path = require('path');
const katex = require('katex');

const mdPath = path.join(__dirname, '..', '..', 'manuscript', 'FINAL_MANUSCRIPT.md');
const src = fs.readFileSync(mdPath, 'utf8').replace(/\r\n/g, '\n');
const lines = src.split('\n');

const display = [];
const rest = [];
let i = 0;
while (i < lines.length) {
  const t = lines[i].trim();
  if (t === '$$') {
    const buf = [];
    i++;
    while (i < lines.length && lines[i].trim() !== '$$') { buf.push(lines[i]); i++; }
    display.push(buf.join('\n'));
    i++;
    continue;
  }
  if (t.startsWith('$$') && t.endsWith('$$') && t.length > 4) {
    display.push(t.slice(2, -2));
    i++;
    continue;
  }
  rest.push(lines[i]);
  i++;
}

const inline = [];
const inlineRe = /\$([^$\n]+)\$/g;
for (const line of rest) {
  let m;
  while ((m = inlineRe.exec(line)) !== null) inline.push(m[1]);
}

let failures = 0;
const opts = { throwOnError: true, strict: false, trust: false };

for (const [label, list, displayMode] of [['DISPLAY', display, true], ['INLINE', inline, false]]) {
  let ok = 0;
  const errs = [];
  for (const tex of list) {
    try {
      katex.renderToString(tex, { ...opts, displayMode });
      ok++;
    } catch (e) {
      failures++;
      errs.push({ tex, msg: e.message.replace(/\s+/g, ' ').slice(0, 160) });
    }
  }
  console.log(`${label}: ${ok}/${list.length} rendered`);
  for (const e of errs.slice(0, 12)) {
    console.log('  FAIL tex: ' + JSON.stringify(e.tex.slice(0, 200)));
    console.log('       msg: ' + e.msg);
  }
  if (errs.length > 12) console.log(`  ... and ${errs.length - 12} more failures`);
}

console.log(failures === 0 ? 'ALL MATH OK' : `TOTAL FAILURES: ${failures}`);
process.exit(failures === 0 ? 0 : 1);
