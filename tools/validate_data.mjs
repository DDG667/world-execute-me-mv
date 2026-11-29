#!/usr/bin/env node
import { readFile } from 'node:fs/promises';
const read = async p => JSON.parse(await readFile(new URL(`../${p}`,import.meta.url),'utf8'));
const fail=[];const check=(ok,msg)=>{console.log(`${ok?'PASS':'FAIL'} ${msg}`);if(!ok)fail.push(msg);};
const cues=await read('src/timeline/cues.json');
const lyrics=(await readFile(new URL('../LYRICS.txt',import.meta.url),'utf8')).trim().split(/\r?\n/);
check(cues.lyrics.length===86&&cues.lyrics.every((c,i)=>c.text===lyrics[i]&&c.line===i+1),'86 authoritative lyric lines verbatim');
check(cues.sections.length===15&&cues.sections.every((s,i)=>!i||s.start===cues.sections[i-1].end),'15 contiguous sections');
check(Math.abs(cues.duration-211.94449)<.002,'audio duration 211.94449 s');
check(cues.beats.length>200&&cues.downbeats.length>40,'beat/downbeat analysis populated');
for(const n of [65,66,67])check(cues.lyrics[n-1].keywords.length===4,`L${n} has four execution hits`);
check(cues.lyrics[85].keywords.length===1,'L86 final execution hit');
try{
 const f=await read('src/data/audio-features.json');
 const nums=[...f.rms,...f.onset,...f.bands.flat()];
 check(nums.length>10000&&nums.every(Number.isFinite),'deterministic audio features finite and populated');
 check(f.bands.every(row=>row.length===f.rms.length),'audio feature clocks aligned');
}catch(e){fail.push(`audio features: ${e.message}`);console.log(`FAIL audio features: ${e.message}`)}
try{
 const g=await read('src/data/gpt2-attention.json');
 const tokens=g.tokens??g.input?.tokens??[];
 check(tokens.length>16,'real GPT-2 token sequence populated');
 check(g.metadata?.n_ctx===1024||g.n_ctx===1024,'GPT-2 n_ctx 1024');
 const matrices=Object.values(g.attention??g.heads??{});
 const flat=matrices.flat(2);
 check(matrices.length===15&&flat.length===52215&&flat.every(x=>Number.isFinite(x)&&x>=-1e-6&&x<=1+1e-6),'52,215 attention values are finite probabilities');
 check(matrices.every(m=>m.length===59&&m.every(row=>row.length===59&&Math.abs(row.reduce((a,b)=>a+b,0)-1)<2e-6)),'attention matrices are 59×59 and row-normalized');
 let future=0;for(const m of matrices)for(let q=0;q<m.length;q++)for(let k=q+1;k<m.length;k++)if(m[q][k]!==0)future++;
 check(future===0,'future-token attention is exactly zero');
 check(g.input.decodedText===g.source.exactText&&g.tokens.map(t=>t.decoded).join('')===g.source.exactText,'GPT-2 IDs decode to the exact source passage');
 check(g.metadata.checkpoint==='openai-community/gpt2'&&g.metadata.parameterCount===124439808&&g.metadata.weightFileSha256.length===64,'GPT-2 small checkpoint and weight provenance recorded');
}catch(e){fail.push(`GPT-2: ${e.message}`);console.log(`FAIL GPT-2: ${e.message}`)}
try{
 const e=await read('src/data/eggplant-nutrients.json');
 check(e.fdcId===169228,'USDA raw eggplant FDC 169228');
 const flows=e.sankey?.flows??e.flows??[];
 check(flows.length>3&&Math.abs(flows.reduce((s,x)=>s+x.value,0)-100)<1e-6,'eggplant Sankey mass closes to 100 g');
}catch(e){fail.push(`eggplant: ${e.message}`);console.log(`FAIL eggplant: ${e.message}`)}
try{
 const l=await read('src/data/lycopene-spectrum.json');const points=l.points??l.spectrum??[];
 check(points.length>20,'lycopene spectrum populated');
 const maxima=points.map((p,i)=>({...p,i})).filter((p,i)=>i>0&&i<points.length-1&&p.absorbance>points[i-1].absorbance&&p.absorbance>points[i+1].absorbance);
 for(const target of [444,472,503])check(maxima.some(p=>Math.abs(p.wavelength-target)<=2),`lycopene peak near ${target} nm`);
 const strongest=maxima.reduce((a,b)=>a.absorbance>b.absorbance?a:b);
 check(Math.abs(strongest.wavelength-472)<=2,'472 nm is strongest lycopene peak');
}catch(e){fail.push(`lycopene: ${e.message}`);console.log(`FAIL lycopene: ${e.message}`)}
if(fail.length){console.error(`\n${fail.length} validation failure(s)`);process.exit(1);}console.log('\nAll data checks passed.');
