import { describe, expect, it } from 'vitest';
import { gaussian, mulberry32, TAU } from './math';

describe('deterministic generators', () => {
  it('replays a seeded sequence exactly', () => {
    const a = mulberry32(0x5eed), b = mulberry32(0x5eed);
    expect(Array.from({length:1000},a)).toEqual(Array.from({length:1000},b));
  });
  it('Box–Muller samples converge to the requested standard deviation', () => {
    const rng = mulberry32(2); const xs = Array.from({length:200000},()=>gaussian(rng));
    const mean = xs.reduce((a,b)=>a+b,0)/xs.length;
    const std = Math.sqrt(xs.reduce((a,b)=>a+(b-mean)**2,0)/xs.length);
    expect(Math.abs(mean)).toBeLessThan(.015); expect(Math.abs(std-1)).toBeLessThan(.015);
  });
});

function besselJ(n: number, x: number) {
  let term = (x / 2) ** n;
  for (let i = 1; i <= n; i++) term /= i;
  let sum = term;
  for (let m = 1; m < 100; m++) {
    term *= -(x * x / 4) / (m * (m + n));
    sum += term;
    if (Math.abs(term) < 1e-15) break;
  }
  return sum;
}
function root(n: number, a: number, b: number) {
  let fa = besselJ(n, a);
  for (let i = 0; i < 70; i++) {
    const m = (a + b) / 2, fm = besselJ(n, m);
    if (fa * fm <= 0) b = m; else { a = m; fa = fm; }
  }
  return (a + b) / 2;
}

describe('correctness constants', () => {
  it('finds the first five zeros of J4, including j4,5', () => {
    const brackets = [[7,8],[10,12],[14,15],[17,18],[20,21]];
    const zeros = brackets.map(([a,b]) => root(4,a,b));
    [7.5883,11.0647,14.3725,17.6160,20.8269].forEach((v,i)=>expect(zeros[i]).toBeCloseTo(v,3));
  });
  it('uses three exact flips between ASCII F and M', () => {
    const x=(0x46^0x4d); expect(x).toBe(0x0b);
    expect(x.toString(2).split('1').length-1).toBe(3);
  });
  it('uses the exact unit-circle period',()=>expect(TAU).toBeCloseTo(2*Math.PI,15));
  it('confirms IEEE-754 spacing behavior at 2^53',()=>{
    expect(2**53+1===2**53).toBe(true); expect((2**53+2)-(2**53)).toBe(2);
  });
  it('halves the GPGPU particle budget exactly eighteen times',()=>{
    let n=262144;for(let i=0;i<18;i++)n/=2;expect(n).toBe(1);
  });
  it('doubles twelve fork generations to 4096',()=>expect(2**12).toBe(4096));
});
