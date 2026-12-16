// Records index.html as an MP4 with the ragtime music.
//
// The page runs on a virtual clock: timers, requestAnimationFrame and CSS
// animations advance one frame at a time, so the video is smooth however
// slow each screenshot is. The music is rendered offline with the page's
// own Music code and joined to the frames with ffmpeg.
//
// Usage: NODE_PATH=<dir with playwright-core> node record/record.cjs [light|dark]
// Env:   CHROME=<chromium binary>  FPS=30  SCALE=2

const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const theme = process.argv[2] || 'light';
const FPS = +(process.env.FPS || 30);
const SCALE = +(process.env.SCALE || 2);
const HOLD_TITLE = 3;   // seconds on the opening card before Play
const HOLD_END = 3;     // seconds on The End
const dir = __dirname;
const page_url = 'file://' + path.resolve(dir, '..', 'index.html');
const frames = path.join(dir, 'frames-' + theme);
const out = path.join(dir, 'middleware-silent-film-' + theme + '.mp4');

/* Runs in the page before its own scripts: replaces the clock. */
function virtualClock() {
  const realTimeout = window.setTimeout.bind(window);
  let now = 0, id = 1, rafs = [];
  const timers = new Map(), started = new Map();
  performance.now = () => now;
  Date.now = () => 1.7e12 + now;
  window.setTimeout = (fn, ms, ...a) => { const i = id++; timers.set(i, { t: now + Math.max(0, ms || 0), fn, a }); return i; };
  window.clearTimeout = i => timers.delete(i);
  window.setInterval = (fn, ms, ...a) => {
    const i = id++;
    const run = () => { fn(...a); if (timers.has(i)) timers.set(i, { t: now + ms, fn: run, a: [] }); };
    timers.set(i, { t: now + ms, fn: run, a: [] }); return i;
  };
  window.clearInterval = i => timers.delete(i);
  window.requestAnimationFrame = cb => { rafs.push(cb); return rafs.length; };
  const flush = () => new Promise(r => realTimeout(r, 0));   // lets promise chains finish
  window.__advance = async ms => {
    const target = now + ms;
    for (;;) {
      let next = null;
      for (const [i, t] of timers) if (t.t <= target && (!next || t.t < next[1].t)) next = [i, t];
      if (!next) break;
      timers.delete(next[0]); now = next[1].t;
      try { next[1].fn(...next[1].a); } catch (e) { console.error(e); }
      await flush();
    }
    now = target;
    const cbs = rafs; rafs = [];
    cbs.forEach(cb => { try { cb(now); } catch (e) { console.error(e); } });
    await flush();
    for (const an of document.getAnimations()) {               // CSS transitions and keyframes
      if (!started.has(an)) { started.set(an, now); an.pause(); }
      an.currentTime = now - started.get(an);
    }
  };
}

/* Runs in a blank page: renders the music with OfflineAudioContext, returns 16-bit PCM as base64. */
async function renderMusic({ src, seconds }) {
  const rate = 44100;
  let off = null;
  class T extends OfflineAudioContext {
    constructor() { super(1, Math.ceil(rate * seconds), rate); off = this; }
    resume() { return Promise.resolve(); }
    suspend() { return Promise.resolve(); }
  }
  const Music = new Function('AudioContext', 'window', src + ';return Music;')(T, { AudioContext: T });
  Music.play();
  const d = (await off.startRendering()).getChannelData(0);
  const pcm = new Int16Array(d.length);
  for (let i = 0; i < d.length; i++) pcm[i] = Math.max(-1, Math.min(1, d[i])) * 32767;
  let s = ''; const b = new Uint8Array(pcm.buffer);
  for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
  return btoa(s);
}

function wav(pcm, rate) {
  const h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + pcm.length, 4); h.write('WAVE', 8);
  h.write('fmt ', 12); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22);
  h.writeUInt32LE(rate, 24); h.writeUInt32LE(rate * 2, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34);
  h.write('data', 36); h.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([h, pcm]);
}

(async () => {
  fs.rmSync(frames, { recursive: true, force: true }); fs.mkdirSync(frames);
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  const ctx = await browser.newContext({ viewport: { width: 1000, height: 700 }, deviceScaleFactor: SCALE, colorScheme: theme });
  const page = await ctx.newPage();
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log('page:', m.text()); });
  await page.addInitScript(() => { localStorage.setItem('fig-cards', 'on'); localStorage.setItem('fig-music', 'off'); });
  await page.addInitScript(virtualClock);
  await page.goto(page_url);
  await page.evaluate(() => document.fonts.ready.then(() => 1));
  await page.waitForFunction(() => document.getElementById('cardgo'));
  await page.addStyleTag({ content: '.cardbtn{visibility:hidden}' });   // no buttons in the film
  const box = () => page.evaluate(() => { const r = document.querySelector('.screen').getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; });
  const size = await box();

  const step = 1000 / FPS;
  let n = 0, playAt = null, endAt = null;
  const shot = async () => {   // the page header changes height between scenes, so find the screen again each frame
    const b = await box();
    await page.screenshot({ clip: { x: b.x, y: b.y, width: size.width, height: size.height }, type: 'jpeg', quality: 92, path: path.join(frames, String(n++).padStart(5, '0') + '.jpg') }); };
  for (;;) {
    if (playAt === null && n >= HOLD_TITLE * FPS) { playAt = n; await page.evaluate(() => document.getElementById('cardgo').click()); }
    if (playAt !== null && endAt === null && await page.evaluate(() => /The End/.test(document.getElementById('cardt').textContent))) endAt = n;
    if (endAt !== null && n >= endAt + HOLD_END * FPS) break;
    await page.evaluate(ms => window.__advance(ms), step);
    await shot();
    if (n % (FPS * 5) === 0) console.log('frame', n, (n / FPS).toFixed(0) + 's');
    if (n > FPS * 300) throw new Error('No End card after 300 s');
  }

  const html = fs.readFileSync(path.resolve(dir, '..', 'index.html'), 'utf8');
  const a = html.indexOf('var Music=(function(){'), b = html.indexOf('var useMusic', a);
  const seconds = (n - playAt) / FPS + 1;
  const src = html.slice(a, b).replace('ctx.currentTime+1.5', 'ctx.currentTime+' + seconds);   // schedule the whole tune at once
  const blank = await ctx.newPage();
  const pcm = Buffer.from(await blank.evaluate(renderMusic, { src, seconds }), 'base64');
  fs.writeFileSync(path.join(dir, 'music.wav'), wav(pcm, 44100));
  await browser.close();

  const delay = Math.round(playAt / FPS * 1000), fadeAt = (endAt - playAt) / FPS;
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(FPS), '-i', path.join(frames, '%05d.jpg'),
    '-i', path.join(dir, 'music.wav'),
    '-filter_complex', `[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2[v];[1:a]afade=t=out:st=${fadeAt}:d=2,adelay=${delay}|${delay},apad[a]`,
    '-map', '[v]', '-map', '[a]', '-shortest', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'slow',
    '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out], { stdio: 'inherit' });
  fs.rmSync(frames, { recursive: true, force: true });
  fs.rmSync(path.join(dir, 'music.wav'));
  console.log('wrote', out, (n / FPS).toFixed(1) + 's');
})().catch(e => { console.error(e); process.exit(1); });
