// Phase 19 build step 2: print manuscript.html to A4 PDF via Chrome DevTools Protocol.
// No dependencies: Node 24 has a global WebSocket.
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const http = require('http');

const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9333;
const HTML = path.join(__dirname, 'manuscript.html');
const OUT = path.join(__dirname, '..', 'FINAL_MANUSCRIPT.pdf');
const PROFILE = path.join(__dirname, 'chrome-profile');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const getJson = (url) => new Promise((resolve, reject) => {
  http.get(url, (res) => {
    let d = '';
    res.on('data', (c) => (d += c));
    res.on('end', () => { try { resolve(JSON.parse(d)); } catch (e) { reject(e); } });
  }).on('error', reject);
});

(async () => {
  const chrome = spawn(CHROME, [
    '--headless',
    '--disable-gpu',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-extensions',
    '--hide-scrollbars',
    '--allow-file-access-from-files',
    '--user-data-dir=' + PROFILE,
    '--remote-debugging-port=' + PORT,
    'about:blank',
  ], { stdio: 'ignore' });

  let version = null;
  for (let k = 0; k < 150; k++) {
    try { version = await getJson('http://127.0.0.1:' + PORT + '/json/version'); break; } catch (e) { await sleep(200); }
  }
  if (!version) { chrome.kill(); throw new Error('Chrome DevTools endpoint never came up'); }
  console.log('browser: ' + version.Browser);

  const ws = new WebSocket(version.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); });

  let nextId = 1;
  const pending = new Map();
  const events = [];
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
      else resolve(msg.result);
    } else if (msg.method) {
      events.push(msg);
    }
  });

  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    ws.send(JSON.stringify(payload));
  });

  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  await send('Page.enable', {}, sessionId);
  await send('Runtime.enable', {}, sessionId);

  const url = 'file:///' + HTML.replace(/\\/g, '/').replace(/^\/+/, '');
  await send('Page.navigate', { url }, sessionId);

  for (let k = 0; k < 300; k++) {
    if (events.some((e) => e.method === 'Page.loadEventFired')) break;
    await sleep(100);
  }
  if (!events.some((e) => e.method === 'Page.loadEventFired')) throw new Error('Page load event never fired');

  const { result } = await send('Runtime.evaluate', {
    expression: `(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map(img => img.complete ? 1 : new Promise(r => { img.onload = img.onerror = r; })));
      return JSON.stringify({
        title: document.title,
        images: document.images.length,
        imagesLoaded: [...document.images].filter(i => i.naturalWidth > 0).length,
        katex: document.querySelectorAll('.katex').length,
        katexErrors: document.querySelectorAll('.katex-error').length,
        tables: document.querySelectorAll('table').length,
        h1: document.querySelectorAll('h1').length,
        h2: document.querySelectorAll('h2').length,
        h3: document.querySelectorAll('h3').length,
        fonts: [...new Set([...document.fonts].map(f => f.family + ':' + f.status))].length
      });
    })()`,
    awaitPromise: true,
    returnByValue: true,
  }, sessionId);
  console.log('dom: ' + result.value);

  const footer =
    '<div style="width:100%;font-family:\'Times New Roman\',serif;font-size:9px;color:#333;text-align:center;">' +
    '<span class="pageNumber"></span></div>';

  const pdf = await send('Page.printToPDF', {
    printBackground: true,
    paperWidth: 210 / 25.4,
    paperHeight: 297 / 25.4,
    marginTop: 0.79,
    marginBottom: 0.87,
    marginLeft: 0.7874,
    marginRight: 0.7874,
    preferCSSPageSize: false,
    displayHeaderFooter: true,
    headerTemplate: '<div></div>',
    footerTemplate: footer,
    scale: 1,
    generateTaggedPDF: true,
    generateDocumentOutline: true,
  }, sessionId);

  fs.writeFileSync(OUT, Buffer.from(pdf.data, 'base64'));
  console.log('wrote ' + OUT + '  (' + (fs.statSync(OUT).size / 1024).toFixed(0) + ' KB)');

  await send('Browser.close').catch(() => {});
  ws.close();
  chrome.kill();
  setTimeout(() => process.exit(0), 500);
})().catch((e) => { console.error('BUILD FAILED: ' + e.message); process.exit(1); });
