import katex from 'katex';
import 'katex/dist/katex.min.css';

export function equation(parent: HTMLElement, tex: string, options: { display?: boolean; className?: string } = {}) {
  const el = document.createElement('div');
  el.className = `equation ${options.display ? 'equation--display' : ''} ${options.className ?? ''}`;
  katex.render(tex, el, { throwOnError: false, displayMode: !!options.display, strict: false, output: 'htmlAndMathml' });
  parent.append(el);
  return el;
}

export function label(parent: HTMLElement, text: string, className = '') {
  const el = document.createElement('div');
  el.className = `data-label ${className}`;
  el.textContent = text;
  parent.append(el);
  return el;
}

export function terminal(parent: HTMLElement, lines: string[], className = '') {
  const el = document.createElement('pre');
  el.className = `terminal ${className}`;
  el.textContent = lines.join('\n');
  parent.append(el);
  return el;
}

export function position(el: HTMLElement, x: number, y: number, anchor = 'left') {
  el.style.left = `${x * 100}%`;
  el.style.top = `${y * 100}%`;
  el.style.textAlign = anchor;
  return el;
}
