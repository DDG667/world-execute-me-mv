#!/usr/bin/env node
import { chromium } from '@playwright/test';
import { spawn } from 'node:child_process';
import { mkdir, access, rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const has = name => args.includes(`--${name}`);
const start = Number(option('start', '0'));
const end = Number(option('end', '211.94449'));
const fps = Number(option('fps', '60'));
const width = Number(option('width', '1920'));
const height = Number(option('height', '1080'));
const out = path.resolve(root, option('output', 'render'));
let url = option('url', 'http://127.0.0.1:4173');
let server;

async function waitForServer() {
  for (let i = 0; i < 120; i++) {
    try { const r = await fetch(url); if (r.ok) return; } catch { /* starting */ }
    await new Promise(r => setTimeout(r, 250));
  }
  throw new Error(`Preview server did not start: ${url}`);
}

if (!has('url')) {
  try { await fetch(url); } catch {
    server = spawn('npm', ['run', 'preview', '--', '--port', '4173'], { cwd: root, stdio: 'ignore' });
    await waitForServer();
  }
}

await mkdir(path.join(out, 'frames'), { recursive: true });
const gpuArgs = process.env.SOFTWARE_GL || process.platform !== 'linux' ? [] : ['--use-gl=angle','--use-angle=vulkan','--ignore-gpu-blocklist','--enable-features=Vulkan','--enable-gpu-rasterization','--enable-zero-copy','--disable-software-rasterizer','--num-raster-threads=8'];
const browser = await chromium.launch({ headless: true, args: ['--autoplay-policy=no-user-gesture-required', '--disable-dev-shm-usage', ...gpuArgs] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', e => errors.push(String(e)));
page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
await page.goto(`${url}/?render=1&t=${start}`, { waitUntil: 'networkidle', timeout: 120000 });
await page.waitForFunction(() => window.__filmReady === true, undefined, { timeout: 120000 });
const gpu = await page.evaluate(() => {
  const gl = document.querySelector('canvas.webgl').getContext('webgl2');
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
});
console.log(`WebGL renderer: ${gpu}`);
if (!process.env.SOFTWARE_GL && process.platform === 'linux' && !/NVIDIA/i.test(gpu)) {
  throw new Error(`NVIDIA GPU rendering was requested, but WebGL is using: ${gpu}. Set SOFTWARE_GL=1 only if CPU rendering is intentional.`);
}
const count = Math.round((end - start) * fps);
const pngFrames = has('png');
const frameExtension = pngFrames ? 'png' : 'jpg';
console.log(`Rendering ${count} frames · ${width}×${height} · ${fps} fps · ${start}–${end}s · ${pngFrames ? 'PNG' : 'JPEG 95'} intermediates`);
for (let i = 0; i < count; i++) {
  const t = start + i / fps;
  await page.evaluate(t => window.__renderFrame(t), t);
  await page.screenshot({ path: path.join(out, 'frames', `frame_${String(i).padStart(6, '0')}.${frameExtension}`), type: pngFrames ? 'png' : 'jpeg', quality: pngFrames ? undefined : 95, animations: 'disabled' });
  if (i % fps === 0) console.log(`  ${(i / fps).toFixed(0)}s / ${(end - start).toFixed(0)}s`);
}
await browser.close();
if (server) server.kill('SIGTERM');
if (errors.length) {
  console.error('Browser reported errors:'); errors.forEach(e => console.error(e)); process.exitCode = 2;
}
if (has('no-mux')) process.exit(process.exitCode ?? 0);
const video = path.join(out, 'world-execute-me.mp4');
const videoCodecArgs = process.env.SOFTWARE_GL
  ? ['-c:v','libx264','-preset','medium','-crf','17']
  : ['-c:v','h264_nvenc','-preset','p4','-tune','hq','-rc','vbr','-cq','17','-b:v','0','-spatial-aq','1','-temporal-aq','1'];
console.log(`Muxing audio with ${process.env.SOFTWARE_GL ? 'CPU libx264' : 'NVIDIA NVENC'}…`);
await new Promise((resolve, reject) => {
  const ff = spawn('ffmpeg', ['-y','-framerate',String(fps),'-i',path.join(out,'frames',`frame_%06d.${frameExtension}`),'-ss',String(start),'-i',path.join(root,'public/audio/world-execute-me.mp3'),'-t',String(end-start),...videoCodecArgs,'-pix_fmt','yuv420p','-c:a','aac','-b:a','320k','-movflags','+faststart','-shortest',video], { stdio: 'inherit' });
  ff.on('error', reject); ff.on('exit', code => code === 0 ? resolve() : reject(new Error(`ffmpeg exited ${code}`)));
});
if (has('clean-frames')) await rm(path.join(out, 'frames'), { recursive: true, force: true });
console.log(video);
