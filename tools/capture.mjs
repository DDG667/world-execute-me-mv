#!/usr/bin/env node
import { chromium } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const url=process.env.FILM_URL||'http://127.0.0.1:5173';
const dir=path.join(root,'docs/screenshots');await mkdir(dir,{recursive:true});
const times=process.argv.slice(2).map(Number).filter(Number.isFinite);
const shots=times.length?times:[.3,4,6.8,10.8,12,16,27,30,32,35,39,43,45,47,48.5,50,52,54,57.5,58,60,62,65,68,70,75,77,79,82,85,88,90,92,94,97,99,102,104,106,109,111,113,115,117.6,119,121,124,127,129,131,132,134,140,145,147,148,150,152,154,156,158,160,161.8,162.6,164,166,168,171,174,179,181,183,186,188,190,205,206.2,206.8,207.2,210,211.8];
const gpuArgs=process.env.SOFTWARE_GL||process.platform!=='linux'?[]:['--use-gl=angle','--use-angle=vulkan','--ignore-gpu-blocklist','--enable-features=Vulkan'];
const browser=await chromium.launch({headless:true,args:['--autoplay-policy=no-user-gesture-required','--disable-dev-shm-usage',...gpuArgs]});
const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1});
const errors=[];page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
await page.goto(`${url}/?render=1&t=0`,{waitUntil:'domcontentloaded',timeout:120000});
await page.waitForFunction(()=>window.__filmReady===true,undefined,{timeout:120000});
for(const t of shots){
 await page.evaluate(t=>window.__renderFrame(t),t);
 await page.screenshot({path:path.join(dir,`${t.toFixed(3).padStart(7,'0')}.jpg`),quality:92,animations:'disabled'});
 console.log(`captured ${t.toFixed(3)}s`);
}
await browser.close();
if(errors.length){console.error(errors.join('\n'));process.exitCode=2;}
