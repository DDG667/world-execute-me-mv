#!/usr/bin/env node
import { chromium } from '@playwright/test';
const url=process.env.FILM_URL||'http://127.0.0.1:5173';
const gpuArgs=process.env.SOFTWARE_GL||process.platform!=='linux'?[]:['--use-gl=angle','--use-angle=vulkan','--ignore-gpu-blocklist','--enable-features=Vulkan'];
const browser=await chromium.launch({headless:true,args:['--autoplay-policy=no-user-gesture-required','--disable-dev-shm-usage',...gpuArgs]});
const width=Number(process.env.CHECK_WIDTH||1920),height=Number(process.env.CHECK_HEIGHT||1080);
const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
const errors=[],warnings=[];
page.on('pageerror',e=>errors.push(String(e)));
page.on('console',m=>{if(m.type()==='error')errors.push(m.text());if(m.type()==='warning')warnings.push(m.text());});
await page.goto(`${url}/?render=1&t=0`,{waitUntil:'networkidle',timeout:120000});
await page.waitForFunction(()=>window.__filmReady===true,undefined,{timeout:120000});
const result=await page.evaluate(()=>window.__FILM__.getCues());
// Fully warm S01's late weight stage so first-time GPU uploads are not mistaken for leaks.
await page.evaluate(()=>window.__renderFrame(10));
const baseline=await page.evaluate(()=>({...window.__FILM__.renderer.info.memory}));
const rows=[];
for(const s of result.sections){
 const t=(s.start+s.end)/2;
 await page.evaluate(t=>window.__renderFrame(t),t);
 const stats=await page.evaluate(()=>{
  const canvas=document.querySelector('canvas.webgl');const gl=canvas.getContext('webgl2');const w=gl.drawingBufferWidth,h=gl.drawingBufferHeight;
  const px=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,px);let sum=0,sum2=0,n=0,max=0;
  for(let y=0;y<64;y++)for(let x=0;x<64;x++){
   const p=(Math.floor((y+.5)*h/64)*w+Math.floor((x+.5)*w/64))*4;
   const l=(px[p]+px[p+1]+px[p+2])/3;sum+=l;sum2+=l*l;max=Math.max(max,l);n++;
  }
  return {mean:sum/n,variance:sum2/n-(sum/n)**2,max,memory:{...window.__FILM__.renderer.info.memory}};
 });
 const hash=()=>page.evaluate(()=>{
  const c=document.querySelector('canvas.webgl');const data=c.toDataURL('image/png');let h=2166136261;
  for(let i=0;i<data.length;i++){h^=data.charCodeAt(i);h=Math.imul(h,16777619);}return h>>>0;
 });
 const a=await hash();await page.evaluate(t=>window.__renderFrame(t+.25),t+.25);await page.evaluate(t=>window.__renderFrame(t),t);const b=await hash();
 rows.push({id:s.id,t,...stats,deterministic:a===b,hash:a});
 console.log(`${s.id} mean=${stats.mean.toFixed(2)} variance=${stats.variance.toFixed(2)} max=${stats.max.toFixed(0)} deterministic=${a===b} geo=${stats.memory.geometries} tex=${stats.memory.textures}`);
}
await page.evaluate(()=>window.__renderFrame(10));
const revisit=await page.evaluate(()=>({...window.__FILM__.renderer.info.memory}));
console.log(`S01 revisit: geo=${revisit.geometries} (warmed ${baseline.geometries}) tex=${revisit.textures} (warmed ${baseline.textures})`);
console.log('Warnings:',warnings.length);warnings.slice(0,10).forEach(w=>console.log(' ',w));
console.log('Errors:',errors.length);errors.forEach(e=>console.log(' ',e));
await browser.close();
const bad=rows.filter(r=>!r.deterministic||(r.id!=='S15'&&r.variance<2)||(r.id==='S15'&&r.max<20));
const unexpectedWarnings=warnings.filter(w=>!w.includes('GPU stall due to ReadPixels')&&!w.includes('GL Driver Message'));
if(revisit.geometries>baseline.geometries+4||revisit.textures>baseline.textures+4)bad.push({id:'GPU-memory'});
if(errors.length||bad.length||unexpectedWarnings.length){console.error('Failures:',bad.map(r=>r.id));unexpectedWarnings.forEach(w=>console.error('Warning:',w));process.exit(1);}
console.log('All chapter smoke/determinism checks passed.');
