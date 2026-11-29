#!/usr/bin/env node
import { chromium } from '@playwright/test';
import { writeFile } from 'node:fs/promises';
const url=process.env.FILM_URL||'http://127.0.0.1:5173';
const gpuArgs=process.env.SOFTWARE_GL||process.platform!=='linux'?[]:['--use-gl=angle','--use-angle=vulkan','--ignore-gpu-blocklist','--enable-features=Vulkan'];
const browser=await chromium.launch({headless:true,args:['--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required',...gpuArgs]});
const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1});
const errors=[],warnings=[],sections=new Set();
page.on('pageerror',e=>errors.push(String(e)));
page.on('console',m=>{if(m.type()==='error')errors.push(m.text());if(m.type()==='warning')warnings.push(m.text());});
await page.goto(`${url}/?t=0`,{waitUntil:'domcontentloaded',timeout:120000});
await page.waitForFunction(()=>window.__filmReady===true,undefined,{timeout:120000});
await page.locator('.start button').click();
await page.waitForFunction(()=>window.__FILM__.isPlaying(),undefined,{timeout:30000});
await page.evaluate(()=>{
 window.__passSamples=[];
 window.__passTimer=setInterval(()=>{
  const f=window.__FILM__,c=f.getCues();
  window.__passSamples.push({t:f.getTime(),fps:f.fps,frameMs:f.frameMs,section:c.sections[f.activeIndex]?.id,memory:{...f.renderer.info.memory},calls:f.renderer.info.render.calls,triangles:f.renderer.info.render.triangles,points:f.renderer.info.render.points});
 },1000);
});
console.log('Full audio playthrough started');
await page.waitForFunction(()=>window.__FILM__.getTime()>=window.__FILM__.getCues().duration,undefined,{timeout:245000});
const result=await page.evaluate(()=>{clearInterval(window.__passTimer);const f=window.__FILM__;return {samples:window.__passSamples,finalTime:f.getTime(),duration:f.getCues().duration,playing:f.isPlaying(),memory:{...f.renderer.info.memory},renderer:(()=>{const gl=f.renderer.getContext(),e=gl.getExtension('WEBGL_debug_renderer_info');return e?gl.getParameter(e.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER)})()};});
result.samples.forEach(s=>sections.add(s.section));
const fps=result.samples.map(s=>s.fps),frameMs=result.samples.map(s=>s.frameMs);
const report={measuredAt:new Date().toISOString(),renderer:result.renderer,resolution:{width:1920,height:1080},duration:result.duration,finalTime:result.finalTime,playingAtEnd:result.playing,sectionsVisited:[...sections],sampleCount:result.samples.length,minFps:Math.min(...fps),meanFps:fps.reduce((a,b)=>a+b,0)/fps.length,maxFrameMs:Math.max(...frameMs),finalMemory:result.memory,errors,warnings: warnings.filter(w=>!w.includes('GPU stall due to ReadPixels')&&!w.includes('GL Driver Message')),samples:result.samples};
await writeFile(new URL('../docs/fullpass.json',import.meta.url),JSON.stringify(report,null,2)+'\n');
console.log(`Complete: ${result.finalTime.toFixed(3)}s · min ${report.minFps.toFixed(1)} fps · max frame ${report.maxFrameMs.toFixed(2)} ms · ${report.sectionsVisited.length}/15 sections · errors ${errors.length}`);
await browser.close();
if(errors.length||report.warnings.length||report.sectionsVisited.length<15||result.finalTime<result.duration-.05){console.error(report.errors,report.warnings);process.exit(1);}
