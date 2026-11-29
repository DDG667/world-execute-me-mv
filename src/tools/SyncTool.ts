import type { Engine } from '../core/types';

/** Frame-refinement tool. It edits the loaded cue table only; export produces a new JSON file. */
export function mountSyncTool(film: Engine) {
  const cues = film.getCues();
  let line = 0;
  let keywordIndex = 0;
  const panel = document.createElement('aside');
  panel.className = 'sync-tool';
  panel.innerHTML = `<div class="sync-title">TAP-TO-SYNC / 60 fps</div>
    <div class="sync-current-line">1</div><div class="sync-line"></div><div class="sync-time">0.000 s</div>
    <div class="sync-help">[ / ] line · , / . keyword · T onset · Y release · K tap keyword (auto-advances) · P export</div>
    <div class="sync-actions"><button data-act="prev">← line</button><button data-act="next">line →</button><button data-act="export">EXPORT CUES</button></div>`;
  document.body.append(panel);
  const text = panel.querySelector('.sync-line')!;
  const clock = panel.querySelector('.sync-time')!;
  const current = panel.querySelector('.sync-current-line')!;
  const update = () => {
    const c = cues.lyrics[line]; current.textContent = String(c.line);
    const marks = c.keywords.map((k, i) => `${i === keywordIndex ? '▶' : ' '} ${k.text}: ${k.start.toFixed(3)}`).join('\n');
    text.textContent = `L${c.line} ${c.text}\n${c.start.toFixed(3)} → ${c.end.toFixed(3)}${marks ? `\n${marks}` : ''}`;
  };
  const select = (i: number) => {
    line = Math.max(0, Math.min(cues.lyrics.length - 1, i)); keywordIndex = 0;
    film.setTime(cues.lyrics[line].start); update();
  };
  const exportCues = () => {
    const blob = new Blob([JSON.stringify({ ...cues, metadata: { ...cues.metadata, refinedWith: 'in-browser tap-to-sync' } }, null, 2)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'cues.refined.json'; a.click(); URL.revokeObjectURL(a.href);
  };
  panel.querySelector('[data-act="prev"]')!.addEventListener('click', () => select(line - 1));
  panel.querySelector('[data-act="next"]')!.addEventListener('click', () => select(line + 1));
  panel.querySelector('[data-act="export"]')!.addEventListener('click', exportCues);
  const onKey = (e: KeyboardEvent) => {
    const key = e.key.toLowerCase();
    if (!['t','y','k','p','[',']',',','.'].includes(key)) return;
    e.preventDefault();
    if (key === '[') return select(line - 1);
    if (key === ']') return select(line + 1);
    if (key === ',') { keywordIndex = Math.max(0, keywordIndex - 1); return update(); }
    if (key === '.') { keywordIndex = Math.min(cues.lyrics[line].keywords.length - 1, keywordIndex + 1); return update(); }
    if (key === 'p') return exportCues();
    const c = cues.lyrics[line]; const t = film.getTime();
    if (key === 't') c.start = t;
    if (key === 'y') c.end = t;
    if (key === 'k' && c.keywords.length) {
      c.keywords[keywordIndex].start = t;
      keywordIndex = Math.min(c.keywords.length - 1, keywordIndex + 1);
    }
    film.setTime(t + 1 / 60); update();
  };
  window.addEventListener('keydown', onKey);
  const timer = window.setInterval(() => { clock.textContent = `${film.getTime().toFixed(3)} s · frame ${Math.round(film.getTime() * 60)}`; }, 40);
  update();
  return () => { clearInterval(timer); window.removeEventListener('keydown', onKey); panel.remove(); };
}
