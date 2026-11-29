#!/usr/bin/env node
import { chromium } from '@playwright/test';
import { writeFile } from 'node:fs/promises';
const url=process.env.FILM_URL||'http://127.0.0.1:5173';
const width=Number(process.env.BENCH_WIDTH||1920),height=Number(process.env.BENCH_HEIGHT||1080),frames=Number(process.env.BENCH_FRAMES||90);
const gpuArgs=process.env.SOFTWARE_GL||process.platform!=='linux'?[]:['--use-gl=angle','--use-angle=vulkan','--ignore-gpu-blocklist','--enable-features=Vulkan'];
const browser=await chromium.launch({headless:true,args:['--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required',...gpuArgs]});
const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
await page.goto(`${url}/?render=1&t=0`,{waitUntil:'domcontentloaded',timeout:120000});
await page.waitForFunction(()=>window.__filmReady===true,undefined,{timeout:120000});
const cues=await page.evaluate(()=>window.__FILM__.getCues());
const rows=[];
for(const s of cues.sections){
 const t=(s.start+s.end)/2;
 const row=await page.evaluate(async({t,frames})=>{
  const film=window.__FILM__,intervals=[];let last=null;
  // Warm up this chapter, then measure actual browser animation-frame cadence.
  for(let i=-8;i<frames;i++){
   await new Promise(resolve=>requestAnimationFrame(resolve));
   const now=performance.now();
   film.setTime(t+Math.max(0,i)/60);film.renderAt(t+Math.max(0,i)/60);
   if(i>=0){if(last!==null)intervals.push(now-last);last=now;}
  }
  intervals.sort((a,b)=>a-b);
  const mean=intervals.reduce((a,b)=>a+b,0)/intervals.length;
  const p95=intervals[Math.min(intervals.length-1,Math.floor(intervals.length*.95))];
  return {meanMs:mean,medianMs:intervals[Math.floor(intervals.length/2)],p95Ms:p95,minMs:intervals[0],maxMs:intervals.at(-1),effectiveFps:1000/mean,below55Fps:intervals.filter(x=>x>1000/55).length/intervals.length,calls:film.renderer.info.render.calls,triangles:film.renderer.info.render.triangles,points:film.renderer.info.render.points};
 },{t,frames});
 rows.push({id:s.id,t,...row});console.log(`${s.id} ${row.meanMs.toFixed(2)} ms · ${row.effectiveFps.toFixed(1)} fps · p95 ${row.p95Ms.toFixed(2)} ms · <55fps ${(row.below55Fps*100).toFixed(1)}% · calls ${row.calls}`);
}
const gpu=await page.evaluate(()=>{const gl=window.__FILM__.renderer.getContext(),ext=gl.getExtension('WEBGL_debug_renderer_info');return {renderer:ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER),vendor:ext?gl.getParameter(ext.UNMASKED_VENDOR_WEBGL):gl.getParameter(gl.VENDOR),userAgent:navigator.userAgent};});
const report={measuredAt:new Date().toISOString(),environment:gpu,resolution:{width,height},framesPerScene:frames,method:'Continuous requestAnimationFrame cadence with renderAt(t); 8 warm-up frames excluded. No synchronous GPU-queue benchmark.',note:'Headless Chromium with explicit ANGLE/Vulkan GPU selection on Linux; not an Apple M1 benchmark.',rows};
await writeFile(new URL('../docs/performance.json',import.meta.url),JSON.stringify(report,null,2)+'\n');
await browser.close();
