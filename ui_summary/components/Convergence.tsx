// SPDX-License-Identifier: Apache-2.0
import { useId } from 'react';
import type { Frame } from '../simulation';

export function formatValue(value: number) {
  if (value === 0) return '0';
  if (Math.abs(value) < .0001 || Math.abs(value) >= 10000) return value.toExponential(2);
  return value.toFixed(4);
}

export function Convergence({ run, step }: { run: Frame[]; step: number }) {
  const id = useId();
  const last = run[step].best.value;
  const first = run[0].best.value;
  // Noise can push observations to the score floor. Never plot log(0)
  // or turn an exact zero into a positive best value.
  const log = last > 0;
  const low = log ? Math.floor(Math.log10(last)) : 0;
  const high = log ? Math.max(low + 1, Math.ceil(Math.log10(first))) : first || 1;
  const interval = log ? Math.ceil((high - low) / 4) : high / 3;
  const ticks = Array.from({ length: 1 + Math.floor((high - low) / interval) }, (_, i) => low + interval * i);
  const end = Math.max(4, step);
  const x = (i: number) => 51 + i * 297 / end;
  const y = (v: number) => 128 - (v - low) / (high - low) * 115;
  const bottom = y(low);
  const stride = [1, 2, 5, 10, 15, 20, 25, 40, 50, 75].find(v => end <= v * 5) ?? 75;

  // A step plot changes only on an actual improvement.
  let path = '';
  let prev = Infinity;
  let height = 0;
  for (let i = 0; i <= step; i++) {
    const v = run[i].best.value;
    if (v === prev) continue;
    height = y(log ? Math.log10(v) : v);
    path += i === 0 ? 'M51 ' + height : ' H' + x(i) + ' V' + height;
    prev = v;
  }
  path += ' H' + x(step);
  return <div className="convergence">
    <div className="sim-row"><h3 className="caption">Convergence</h3><span>{log ? 'Log' : 'Linear'} scale</span></div>
    <svg viewBox="0 0 360 156" role="img" aria-label={'Best observed value by iteration. From ' + formatValue(first) + ' to ' + formatValue(last) + ' over ' + step + ' iterations.'}>
      <defs>
        <linearGradient id={id} x2="0" y2="1">
          <stop stopColor="var(--blue)" stopOpacity=".16"/>
          <stop offset="100%" stopColor="var(--blue)" stopOpacity=".015"/>
        </linearGradient>
      </defs>
      {ticks.map(v => {
        const label = log ? 10 ** v : v;
        return <g key={v}>
          <path d={'M51 ' + y(v) + 'H348'} stroke="var(--rule)" strokeDasharray="2 4" />
          <text x="41" y={y(v) + 4} textAnchor="end">{+label.toPrecision(2)}</text>
        </g>;
      })}
      {Array.from({ length: Math.floor(end / stride) + 1 }, (_, i) =>
        <text key={i} x={x(i * stride)} y="150" textAnchor="middle">{i * stride}</text>)}
      <path d={path + ' V' + bottom + ' H51 Z'} fill={'url(#' + id + ')'} />
      <path d={path} fill="none" stroke="var(--blue)" strokeWidth="2.25" strokeLinejoin="round" />
      <circle cx={x(step)} cy={height} r="4" fill="var(--blue)" />
    </svg>
  </div>;
}
