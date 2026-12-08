// Phase 22 QA: structural + text validation of the rebuilt PDF (pdfjs, read-only).
const fs = require('fs');
const path = require('path');

const PDF = path.join(__dirname, '..', 'FINAL_MANUSCRIPT.pdf');
const QA = path.join(__dirname, 'qa');

(async () => {
  const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs');
  const data = new Uint8Array(fs.readFileSync(PDF));
  const doc = await pdfjs.getDocument({
    data,
    useSystemFonts: false,
    standardFontDataUrl: path.join(__dirname, 'node_modules', 'pdfjs-dist', 'standard_fonts') + path.sep,
    isEvalSupported: false,
  }).promise;

  const meta = await doc.getMetadata();
  const out = { pages: doc.numPages, info: meta.info, pagesDetail: [] };
  const textAll = [];
  const sizeSet = new Set();
  const outside = [];
  const linkList = [];
  const imageSet = new Map();
  const fonts = new Set();
  let mathGlyphs = 0;

  for (let n = 1; n <= doc.numPages; n++) {
    const page = await doc.getPage(n);
    const vp = page.getViewport({ scale: 1 });
    sizeSet.add(vp.width.toFixed(5) + 'x' + vp.height.toFixed(5));
    const rot = page.rotate;

    const tc = await page.getTextContent();
    let chars = 0;
    let lines = new Set();
    for (const it of tc.items) {
      if (!it.str) continue;
      chars += it.str.length;
      const [a, b, c, d, e, f] = it.transform;
      const w = it.width || 0;
      const h = it.height || 0;
      lines.add(Math.round(f));
      if (e < -1.5 || f < -1.5 || e + w > vp.width + 1.5 || f + h > vp.height + 1.5) {
        outside.push({ page: n, str: it.str.slice(0, 40), x: +e.toFixed(2), y: +f.toFixed(2), w: +w.toFixed(2) });
      }
      for (const ch of it.str) if (ch.codePointAt(0) > 0x2ff) mathGlyphs++;
    }
    textAll.push('\n\n===== PAGE ' + n + ' =====\n' + tc.items.map((i) => i.str).join(' '));

    const anns = await page.getAnnotations();
    const links = anns.filter((a) => a.subtype === 'Link');
    for (const l of links) linkList.push({ page: n, url: l.url || null, dest: l.dest || null });
    if (anns.some((a) => a.subtype !== 'Link')) console.log('NON-LINK ANNOT page', n, anns.map((a) => a.subtype));

    const ops = await page.getOperatorList();
    const imgNames = new Set();
    for (let k = 0; k < ops.fnArray.length; k++) {
      if (ops.fnArray[k] === pdfjs.OPS.paintImageXObject || ops.fnArray[k] === pdfjs.OPS.paintJpegXObject) {
        const name = ops.argsArray[k][0];
        if (typeof name === 'string') imgNames.add(name);
      }
    }
    for (const name of imgNames) {
      if (!imageSet.has(n + ':' + name)) {
        imageSet.set(n + ':' + name, { page: n, name });
      }
    }

    out.pagesDetail.push({
      page: n,
      width: +vp.width.toFixed(4),
      height: +vp.height.toFixed(4),
      rotate: rot,
      chars,
      textLines: lines.size,
      links: links.length,
      images: imgNames.size,
    });
    page.cleanup();
  }

  fs.mkdirSync(QA, { recursive: true });
  fs.writeFileSync(path.join(QA, 'extracted.txt'), textAll.join('\n'), 'utf8');

  out.uniquePageSizes = [...sizeSet];
  out.textOutsideBounds = outside;
  out.linkCount = linkList.length;
  out.links = linkList;
  out.imageXObjects = [...imageSet.values()];
  out.nonAsciiGlyphs = mathGlyphs;

  // outline
  const outline = await doc.getOutline();
  const titles = [];
  const walk = (items, d) => { for (const it of items) { titles.push({ depth: d, title: it.title, dest: !!it.dest }); if (it.items) walk(it.items, d + 1); } };
  if (outline) walk(outline, 0);
  out.outlineCount = titles.length;
  out.outline = titles;

  // image intrinsic sizes
  for (const [k, v] of imageSet) {
    const p = await doc.getPage(v.page);
    try {
      const img = await p.objs.get(v.name);
      v.w = img.width; v.h = img.height;
    } catch (e) { v.w = null; }
    p.cleanup();
  }

  fs.writeFileSync(path.join(QA, 'validation.json'), JSON.stringify(out, null, 1));
  console.log('pages', out.pages, 'sizes', out.uniquePageSizes.join(','));
  console.log('outline entries', out.outlineCount, 'links', out.linkCount, 'images(page xobject)', out.imageXObjects.length);
  console.log('text outside bounds', out.textOutsideBounds.length);
  console.log('non-ascii glyphs', out.nonAsciiGlyphs);
  console.log('info', JSON.stringify(out.info));
})().catch((e) => { console.error('VALIDATION FAILED: ' + e.message); process.exit(1); });
