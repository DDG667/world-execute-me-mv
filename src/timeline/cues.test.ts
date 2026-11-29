import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import cues from './cues.json';

const lyrics = readFileSync(new URL('../../LYRICS.txt', import.meta.url),'utf8').trim().split(/\r?\n/);
describe('authoritative timeline',()=>{
  it('contains all 86 lyrics verbatim and in order',()=>{
    expect(cues.lyrics).toHaveLength(86);
    cues.lyrics.forEach((c,i)=>{expect(c.line).toBe(i+1);expect(c.text).toBe(lyrics[i]);});
  });
  it('is ordered, bounded and has fifteen contiguous sections',()=>{
    expect(cues.sections).toHaveLength(15);
    cues.sections.forEach((s,i)=>{expect(s.start).toBeGreaterThanOrEqual(0);expect(s.end).toBeGreaterThan(s.start);if(i)expect(s.start).toBeCloseTo(cues.sections[i-1].end,6);});
    expect(cues.sections.at(-1)!.end).toBeCloseTo(cues.duration,5);
    cues.lyrics.forEach((c,i)=>{expect(c.end).toBeGreaterThan(c.start);if(i)expect(c.start).toBeGreaterThanOrEqual(cues.lyrics[i-1].start);expect(c.end).toBeLessThanOrEqual(cues.duration);});
  });
  it('has ordered beat and downbeat clocks',()=>{
    expect(cues.beats.length).toBeGreaterThan(200);expect(cues.downbeats.length).toBeGreaterThan(40);
    cues.beats.forEach((b,i)=>{if(i)expect(b).toBeGreaterThan(cues.beats[i-1]);});
  });
  it('uses the correct beat period and fills the measured crash gap',()=>{
    expect(cues.metadata.signal_analysis.beat_period_seconds).toBeCloseTo(60/cues.bpm,3);
    expect(cues.sections[10].start).toBe(cues.lyrics[63].end);
    expect(cues.sections[10].end).toBe(cues.lyrics[64].start);
    expect(cues.sections[14].start).toBe(cues.lyrics[85].start - 8);
  });
  it('maps every repeated execution and the final execution',()=>{
    for(const n of [65,66,67])expect(cues.lyrics[n-1].keywords).toHaveLength(4);
    expect(cues.lyrics[85].keywords).toHaveLength(1);
    cues.lyrics.flatMap(c=>c.keywords).forEach(k=>{expect(k.start).toBeGreaterThanOrEqual(0);expect(k.end).toBeGreaterThan(k.start);});
  });
});
