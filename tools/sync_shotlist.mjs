#!/usr/bin/env node
/** Refresh numeric timestamps and lyric text in SHOTLIST.md from the authoritative cues. */
import { readFile, writeFile } from 'node:fs/promises';
const root=new URL('../',import.meta.url);
const cues=JSON.parse(await readFile(new URL('src/timeline/cues.json',root),'utf8'));
let md=await readFile(new URL('docs/SHOTLIST.md',root),'utf8');
const boundary='## Line-by-line edit';
const at=md.indexOf(boundary);
if(at<0)throw new Error('SHOTLIST line table is missing');
let head=md.slice(0,at),tail=md.slice(at);
head=head.replace(/^\| (S\d{2}) \| ([^|]+) \| ([^|]+) \|/gm,(all,id,title)=>{
 const s=cues.sections.find(s=>s.id===id);return s?`| ${id} | ${title} | ${s.start.toFixed(2)}–${s.end.toFixed(2)} |` : all;
});
tail=tail.replace(/^\| (L\d+) \| [^|]+ \| [^|]+ \|/gm,(all,id)=>{
 const c=cues.lyrics.find(c=>c.line===Number(id.slice(1)));return c?`| ${id} | ${c.start.toFixed(2)} | ${c.text} |` : all;
});
tail=tail.replace(/^\| S11 \| [^|]+ \| (?:[^|]+ \| )?instrumental \|/m,(all)=>{
 const a=cues.lyrics[63],b=cues.lyrics[64];return `| S11 | ${a.end.toFixed(2)}–${b.start.toFixed(2)} | instrumental |`;
});
tail=tail.replace(/^\| Outro \| [^|]+ \| instrumental \|/m,(all)=>`| Outro | ${cues.lyrics[85].end.toFixed(2)}–${cues.duration.toFixed(2)} | instrumental |`);
const hits=['## Keyword hits','','| Line | Hit | Keyword | Start | End |','|---:|---:|---|---:|---:|'];
for(const c of cues.lyrics)c.keywords.forEach((k,i)=>hits.push(`| L${c.line} | ${i+1} | ${k.text} | ${k.start.toFixed(3)} | ${k.end.toFixed(3)} |`));
if(tail.includes('## Keyword hits'))tail=tail.replace(/## Keyword hits[\s\S]*?(?=## Transitions and motifs)/,`${hits.join('\n')}\n\n`);
else tail=tail.replace('## Transitions and motifs',`${hits.join('\n')}\n\n## Transitions and motifs`);
md=head+tail;
md=md.replace(/\*\*Status:\*\* authored before scene implementation\. Timing values in this working revision are derived from the supplied audio's waveform structure and a community LRC baseline, then will be replaced by `src\/timeline\/cues.json` after model-assisted alignment\. The JSON is authoritative at playback time; this document records the visual edit\./,'**Status:** authored before scene implementation and synchronized from the authoritative `src/timeline/cues.json`. The JSON drives playback; this document records the visual edit.');
await writeFile(new URL('docs/SHOTLIST.md',root),md);
console.log('SHOTLIST.md synchronized from cues.json');
