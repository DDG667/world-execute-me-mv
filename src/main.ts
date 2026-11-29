import './styles.css';
import { Film } from './core/Film';
import { mountSyncTool } from './tools/SyncTool';

const params = new URLSearchParams(location.search);
const host = document.createElement('div'); host.id = 'film'; document.querySelector('#app')!.append(host);
const film = new Film(host);
let cleanupSync: (() => void) | undefined;
window.addEventListener('keydown', e => film.key(e));
window.addEventListener('resize', () => film.resize());
let scrubbing = false;
let resumeAfterScrub = false;
host.addEventListener('pointerdown', e => {
  if ((e.target as HTMLElement).closest('button,.sync-tool,.start')) return;
  scrubbing = true; resumeAfterScrub = film.isPlaying(); film.pause(); host.setPointerCapture(e.pointerId);
  film.setTime((e.clientX / innerWidth) * film.getCues().duration);
});
host.addEventListener('pointermove', e => {
  if (scrubbing) film.setTime((e.clientX / innerWidth) * film.getCues().duration);
});
host.addEventListener('pointerup', e => {
  scrubbing = false;
  if (host.hasPointerCapture(e.pointerId)) host.releasePointerCapture(e.pointerId);
  if (resumeAfterScrub) void film.play();
  resumeAfterScrub = false;
});
host.addEventListener('pointercancel', () => { scrubbing = false; resumeAfterScrub = false; });
film.init().then(() => {
  if (params.has('sync')) cleanupSync = mountSyncTool(film);
}).catch(error => {
  console.error(error);
  const start = host.querySelector('.start');
  if (start) start.innerHTML = `<div class="start-inner"><div class="start-kicker">BOOT FAILURE</div><h1>${String(error.message).replace(/[<>]/g,'')}</h1><button onclick="location.reload()">retry</button></div>`;
});
window.addEventListener('beforeunload', () => { cleanupSync?.(); film.dispose(); });
