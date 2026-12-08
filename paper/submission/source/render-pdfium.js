// Phase 19 QA: render every page with PDFium (WASM) instead of skia to avoid native crashes.
// Writes qa/page-NN.png and qa/contact-sheet.png.
const fs = require('fs');
const path = require('path');
const { PDFiumLibrary } = require('@hyzyla/pdfium');
const { createCanvas, loadImage } = require('@napi-rs/canvas');

const PDF = path.join(__dirname, '..', 'FINAL_MANUSCRIPT.pdf');
const QA = path.join(__dirname, 'qa');
const SCALE = 2.0;

(async () => {
  const library = await PDFiumLibrary.init();
  const doc = await library.loadDocument(fs.readFileSync(PDF));
  fs.mkdirSync(QA, { recursive: true });

  let n = 0;
  let size = null;
  for (const page of doc.pages()) {
    n++;
    const img = await page.render({ scale: SCALE, background: 0xffffffff });
    if (!size) size = { w: img.width / SCALE, h: img.height / SCALE };
    const canvas = createCanvas(img.width, img.height);
    const ctx = canvas.getContext('2d');
    const id = ctx.createImageData(img.width, img.height);
    id.data.set(img.data);
    ctx.putImageData(id, 0, 0);
    fs.writeFileSync(path.join(QA, 'page-' + String(n).padStart(2, '0') + '.png'), canvas.toBuffer('image/png'));
    page.cleanup?.();
  }
  doc.destroy?.();

  console.log('rendered pages: ' + n);
  console.log('page size (pt): ' + size.w.toFixed(2) + ' x ' + size.h.toFixed(2));

  // contact sheet
  const files = fs.readdirSync(QA).filter((f) => /^page-\d+\.png$/.test(f)).sort();
  const cols = 6;
  const tw = 300;
  const th = Math.round(tw * (size.h / size.w));
  const rows = Math.ceil(files.length / cols);
  const pad = 8;
  const sheet = createCanvas(cols * (tw + pad) + pad, rows * (th + pad + 12) + pad);
  const sctx = sheet.getContext('2d');
  sctx.fillStyle = '#dddddd';
  sctx.fillRect(0, 0, sheet.width, sheet.height);
  for (let k = 0; k < files.length; k++) {
    const x = pad + (k % cols) * (tw + pad);
    const y = pad + Math.floor(k / cols) * (th + pad + 12);
    const im = await loadImage(path.join(QA, files[k]));
    sctx.drawImage(im, x, y, tw, th);
    sctx.fillStyle = '#000';
    sctx.font = '12px sans-serif';
    sctx.fillText('p' + (k + 1), x + 2, y + th + 11);
  }
  fs.writeFileSync(path.join(QA, 'contact-sheet.png'), sheet.toBuffer('image/png'));
  console.log('contact sheet: ' + sheet.width + 'x' + sheet.height);
})().catch((e) => { console.error('PDFIUM RENDER FAILED: ' + e.message); process.exit(1); });
