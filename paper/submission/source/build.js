// Phase 19 build step 1: FINAL_MANUSCRIPT.md (+ references.md bibliography) -> self-contained HTML.
// The authoritative Markdown is only read, never written.
const fs = require('fs');
const path = require('path');
const katex = require('katex');

const ROOT = path.join(__dirname, '..', '..', '..');
const MD = path.join(ROOT, 'paper', 'manuscript', 'FINAL_MANUSCRIPT.md');
const REFS = path.join(ROOT, 'paper', 'manuscript', 'references.md');
const OUT = path.join(__dirname, 'manuscript.html');

const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

const GREEK = { rho: 'ρ', sigma: 'σ', kappa: 'κ', epsilon: 'ε', varepsilon: 'ε', Delta: 'Δ', delta: 'δ', mu: 'μ', pi: 'π', lambda: 'λ', alpha: 'α', beta: 'β', gamma: 'γ' };
const plainMath = (t) => t
  .replace(/\\[a-zA-Z]+/g, (m) => GREEK[m.slice(1)] || '')
  .replace(/[{}]/g, '')
  .replace(/\$/g, '')
  .replace(/\s+/g, ' ')
  .trim();

const katexOpts = { throwOnError: true, strict: false, trust: false, output: 'html' };
const renderMath = (tex, displayMode) => katex.renderToString(tex.trim(), { ...katexOpts, displayMode });

// ---------- inline ----------
function inline(text) {
  const stash = [];
  const put = (html) => { stash.push(html); return '\u0001' + (stash.length - 1) + '\u0001'; };
  let s = text;
  s = s.replace(/`([^`]+)`/g, (m, c) => put('<code>' + esc(c) + '</code>'));
  s = s.replace(/\$([^$]+)\$/g, (m, t) => put(renderMath(t, false)));
  s = esc(s);
  s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (m, t, u) => '<a href="' + u + '">' + t + '</a>');
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, (m, p, u) => p + '<a href="' + u + '">' + u + '</a>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  return s.replace(/\u0001(\d+)\u0001/g, (m, n) => stash[+n]);
}

const imgDataURI = (p) => 'data:image/png;base64,' + fs.readFileSync(p).toString('base64');

// ---------- table ----------
function splitRow(row) {
  // protect math before splitting on pipes
  const stash = [];
  const s = row.replace(/\$[^$]+\$/g, (m) => { stash.push(m); return '\u0002' + (stash.length - 1) + '\u0002'; });
  const cells = s.replace(/^\s*\|/, '').replace(/\|\s*$/, '').split('|').map((c) => c.trim());
  return cells.map((c) => c.replace(/\u0002(\d+)\u0002/g, (m, n) => stash[+n]));
}

function renderTable(rows) {
  const head = splitRow(rows[0]);
  const align = splitRow(rows[1]).map((c) => (c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : 'left'));
  const body = rows.slice(2).map(splitRow);
  const ncol = head.length;
  for (const r of [head, ...body]) {
    if (r.length !== ncol) throw new Error('Table column mismatch: header ' + ncol + ' vs row ' + r.length + '\n' + JSON.stringify(r));
  }
  // Phase 29: small tables are kept on one page so a panel cannot leave a single
  // orphan row at a page foot. Wide tables are still allowed to break.
  const cls = [ncol >= 9 ? 'wide' : '', body.length <= 8 ? 'keep' : ''].filter(Boolean).join(' ');
  const isNumeric = (c) => /^[-\u2212+]?\d+(\.\d+)?$/.test(c);
  const a = (i) => ' style="text-align:' + (align[i] || 'left') + '"';
  let h = '<table' + (cls ? ' class="' + cls + '"' : '') + '><thead><tr>';
  head.forEach((c, i) => { h += '<th' + a(i) + '>' + inline(c) + '</th>'; });
  h += '</tr></thead><tbody>';
  for (const r of body) {
    h += '<tr>';
    r.forEach((c, i) => { h += '<td' + a(i) + (isNumeric(c) ? ' class="num"' : '') + '>' + inline(c) + '</td>'; });
    h += '</tr>';
  }
  return h + '</tbody></table>';
}

// ---------- parse FINAL ----------
const src = fs.readFileSync(MD, 'utf8').replace(/\r\n/g, '\n');
const lines = src.split('\n');
const out = [];
let title = '';
let i = 0;
let firstBlock = true;

const startsBlock = (L) =>
  /^\s*([-*]|\d+\.)\s+/.test(L) || L.trim().startsWith('$$') || /^#{1,6}\s/.test(L.trim()) ||
  L.trim().startsWith('|') || /^!\[/.test(L.trim()) || L.trim().startsWith('>') || /^-{3,}$/.test(L.trim());

while (i < lines.length) {
  const raw = lines[i];
  const t = raw.trim();
  if (!t) { i++; continue; }

  // display math
  if (t.startsWith('$$')) {
    if (t === '$$') {
      const buf = [];
      i++;
      while (i < lines.length && lines[i].trim() !== '$$') { buf.push(lines[i]); i++; }
      i++;
      out.push('<div class="mathblock">' + renderMath(buf.join('\n'), true) + '</div>');
    } else {
      out.push('<div class="mathblock">' + renderMath(t.slice(2, -2), true) + '</div>');
      i++;
    }
    continue;
  }

  // headings
  let hm = /^(#{1,6})\s+(.*)$/.exec(t);
  if (hm) {
    const level = hm[1].length;
    const text = hm[2].trim();
    if (level === 1 && firstBlock) {
      title = plainMath(text);
      out.push('<h1 class="doctitle">' + inline(text) + '</h1>');
      firstBlock = false;
      i++;
      continue;
    }
    if (level === 2 && /^abstract$/i.test(text)) {
      out.push('<h2 class="abstract-title">Abstract</h2>');
      i++;
      continue;
    }
    out.push('<h' + level + '>' + inline(text) + '</h' + level + '>');
    firstBlock = false;
    i++;
    continue;
  }

  // horizontal rule
  if (/^-{3,}$/.test(t)) { out.push('<hr class="sep">'); firstBlock = false; i++; continue; }

  // table
  if (t.startsWith('|')) {
    const rows = [];
    while (i < lines.length && lines[i].trim().startsWith('|')) { rows.push(lines[i].trim()); i++; }
    out.push('<div class="table-block">' + renderTable(rows) + '</div>');
    firstBlock = false;
    continue;
  }

  // image (alt text kept as attribute only)
  const im = /^!\[([^\]]*)\]\(([^)]+)\)$/.exec(t);
  if (im) {
    const abs = path.resolve(path.dirname(MD), im[2]);
    out.push('<p class="figure-img"><img src="' + imgDataURI(abs) + '" alt="' + esc(im[1]) + '"></p>');
    firstBlock = false;
    i++;
    continue;
  }

  // blockquote
  if (t.startsWith('>')) {
    const buf = [];
    while (i < lines.length && lines[i].trim().startsWith('>')) {
      buf.push(lines[i].trim().replace(/^>\s?/, ''));
      i++;
    }
    out.push('<blockquote>' + inline(buf.join(' ')) + '</blockquote>');
    firstBlock = false;
    continue;
  }

  // lists
  if (/^\s*([-*]|\d+\.)\s+/.test(raw)) {
    const ordered = /^\s*\d+\.\s+/.test(raw);
    const startNum = ordered ? parseInt(/^\s*(\d+)\./.exec(raw)[1], 10) : 1;
    const items = [];
    let cur = null;
    while (i < lines.length) {
      const L = lines[i];
      if (!L.trim()) {
        // The manuscript separates list items with blank lines; a blank line only ends
        // the list when the next non-blank line is not another item of the same kind.
        let j = i + 1;
        while (j < lines.length && !lines[j].trim()) j++;
        const next = j < lines.length ? lines[j] : '';
        const sameKind = ordered ? /^\s*\d+\.\s+/.test(next) : /^\s*[-*]\s+/.test(next);
        if (sameKind) { i = j; continue; }
        break;
      }
      const mm = /^\s*([-*]|\d+\.)\s+(.*)$/.exec(L);
      if (mm) { if (cur !== null) items.push(cur); cur = mm[2]; i++; continue; }
      if (cur !== null && /^\s{2,}\S/.test(L)) { cur += ' ' + L.trim(); i++; continue; }
      break;
    }
    if (cur !== null) items.push(cur);
    const tag = ordered ? 'ol' : 'ul';
    const attr = ordered && startNum !== 1 ? ' start="' + startNum + '"' : '';
    out.push('<' + tag + attr + '>' + items.map((x) => '<li>' + inline(x) + '</li>').join('') + '</' + tag + '>');
    firstBlock = false;
    continue;
  }

  // paragraph
  const buf = [];
  while (i < lines.length) {
    const L = lines[i];
    if (!L.trim()) break;
    if (buf.length && startsBlock(L)) break;
    buf.push(L.trim());
    i++;
  }
  const para = buf.join(' ');
  let cls = '';
  if (/^\*\*Author:\*\*/.test(para)) cls = ' class="author"';
  else if (/^\*\*Affiliation:\*\*/.test(para)) cls = ' class="affiliation"';
  else if (/^\*\*Keywords:\*\*/.test(para)) cls = ' class="keywords"';
  else if (/^\*\*Table\s+\d/.test(para)) cls = ' class="table-caption"';
  else if (/^\*\*Figure\s+\d/.test(para)) cls = ' class="figure-caption"';
  else if (/^\*Source:\*/.test(para) || /^\*Panel\s/.test(para)) cls = ' class="source-note"';
  out.push('<p' + cls + '>' + inline(para) + '</p>');
  firstBlock = false;
}

// ---------- bibliography (references.md entries only; its internal provenance note is not manuscript content) ----------
const refLines = fs.readFileSync(REFS, 'utf8').replace(/\r\n/g, '\n').split('\n');
const entries = [];
let cur = null;
for (const L of refLines) {
  const t = L.trim();
  if (!t || /^#\s/.test(t)) continue;
  if (/^Author–date reference list/.test(t)) { cur = null; continue; }
  // an entry starts with a surname followed by a comma (author initials contain periods);
  // continuation lines, if any, are appended.
  if (/^[A-ZÅÄÖ][^,]*,/.test(t)) {
    if (cur) entries.push(cur);
    cur = t;
  } else if (cur) {
    cur += ' ' + t;
  }
}
if (cur) entries.push(cur);
if (entries.length !== 14) throw new Error('Expected 14 bibliography entries, parsed ' + entries.length);

out.push('<h1 class="references-title">References</h1>');
out.push('<div class="references">' + entries.map((e) => '<p>' + inline(e) + '</p>').join('') + '</div>');

// ---------- KaTeX CSS with embedded fonts ----------
let kcss = fs.readFileSync(path.join(__dirname, 'node_modules', 'katex', 'dist', 'katex.min.css'), 'utf8');
const fontDir = path.join(__dirname, 'node_modules', 'katex', 'dist', 'fonts');
// Inline only the url() tokens: KaTeX's @font-face src lists have no trailing ';' before '}',
// so replacing whole src declarations would consume neighbouring rules.
kcss = kcss.replace(/url\(fonts\/([^)]+\.woff2)\)/g, (m, file) => {
  const b64 = fs.readFileSync(path.join(fontDir, path.basename(file))).toString('base64');
  return 'url(data:font/woff2;base64,' + b64 + ')';
});
// Drop the woff/ttf fallbacks so no request points at a missing file.
kcss = kcss.replace(/,url\(fonts\/[^)]+\.woff\) format\("woff"\),url\(fonts\/[^)]+\.ttf\) format\("truetype"\)/g, '');
if (/url\(fonts\//.test(kcss)) throw new Error('KaTeX font URLs were not fully inlined');
if ((kcss.match(/@font-face/g) || []).length !== 20) throw new Error('KaTeX @font-face rules damaged by inlining');

const CSS = `
:root { color-scheme: light; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin:0; font-family:"Times New Roman", Times, serif; font-size:10.5pt; line-height:1.42;
       color:#111; text-align:justify; orphans:2; widows:2;
       hyphens:auto; -webkit-hyphens:auto; }
h1, h2, h3, h4 { font-family:"Times New Roman", Times, serif; color:#111; page-break-after:avoid; break-after:avoid; }
h1.doctitle { font-size:17.5pt; line-height:1.22; text-align:center; margin:0 0 12pt 0; font-weight:bold; }
p.author { text-align:center; font-size:12pt; margin:0 0 2pt 0; }
p.affiliation { text-align:center; font-size:10.5pt; font-style:italic; margin:0 0 16pt 0; }
h2.abstract-title { font-size:12.5pt; text-align:center; margin:14pt 0 6pt 0; font-weight:bold; }
p.keywords { margin:10pt 0 0 0; font-size:9.8pt; text-align:left; }
h1 { font-size:14pt; margin:16pt 0 7pt 0; }
h2 { font-size:11.8pt; margin:13pt 0 5pt 0; }
h3 { font-size:10.9pt; margin:11pt 0 4pt 0; font-weight:bold; }
p { margin:0 0 6.5pt 0; }
ul, ol { margin:2pt 0 7pt 0; padding-left:20pt; }
li { margin:0 0 3pt 0; }
blockquote { margin:7pt 0 8pt 0; padding:5pt 10pt; border-left:2.5pt solid #999; background:#f6f6f6;
             font-size:10pt; page-break-inside:avoid; break-inside:avoid; text-align:left; }
blockquote p { margin:0; }
hr.sep { border:0; border-top:0.75pt solid #9a9a9a; margin:14pt 0 4pt 0; }
.table-block { margin:5pt 0 10pt 0; }
table { width:100%; border-collapse:collapse; table-layout:auto; font-size:8.5pt; line-height:1.22;
        margin:2pt 0 4pt 0; page-break-inside:auto; }
table.wide { font-size:7.3pt; }
th, td { border:0.5pt solid #7a7a7a; padding:2pt 3.2pt; vertical-align:top; overflow-wrap:break-word;
         word-break:normal; hyphens:none; }
th { background:#e9e9e9; font-weight:bold; }
td.num, th.num { white-space:nowrap; }
table.keep { page-break-inside:avoid; break-inside:avoid; }
thead { display:table-header-group; }
tr { page-break-inside:avoid; break-inside:avoid; }
p.table-caption { page-break-after:avoid; break-after:avoid; margin:10pt 0 4pt 0; text-align:left; }
p.figure-img { margin:9pt 0 0 0; text-align:center; page-break-inside:avoid; }
p.figure-img img { max-width:88%; height:auto; }
p.figure-caption { page-break-before:avoid; break-before:avoid; margin:4pt 0 11pt 0; text-align:left; }
p.source-note { font-size:8.8pt; margin:-4pt 0 10pt 0; text-align:left; }
div.mathblock { text-align:center; margin:9pt 0; page-break-inside:avoid; break-inside:avoid; overflow:hidden; }
.katex { font-size:1.03em; }
.katex-display { margin:0.3em 0; }
code { font-family:Consolas, "Courier New", monospace; font-size:0.87em; hyphens:none; }
a { color:#123a7a; text-decoration:none; }
.references p { font-size:9.2pt; margin:0 0 5.5pt 0; padding-left:14pt; text-indent:-14pt; text-align:left; }
h1.references-title { page-break-before:auto; }
strong { font-weight:bold; }
`;

const html = `<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<title>${esc(title)}</title>
<style>${kcss}</style>
<style>${CSS}</style>
</head>
<body>
${out.join('\n')}
</body>
</html>`;

fs.writeFileSync(OUT, html, 'utf8');
console.log('Wrote ' + OUT);
console.log('title: ' + title);
console.log('blocks: ' + out.length + ', bibliography entries: ' + entries.length);
console.log('html size: ' + (fs.statSync(OUT).size / 1024).toFixed(0) + ' KB');
