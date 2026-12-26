// SPDX-License-Identifier: Apache-2.0
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Box, ChevronDown, Layers, Maximize, Minimize, Minus, Pause, Play, Plus,
  RotateCcw, SlidersHorizontal, StepForward, X,
} from 'lucide-react';
import { BENCHMARK_FUNCTIONS } from '../data/sdaoData';
import { createRun, defaults, STEPS, type Options } from '../simulation';
import { Convergence, formatValue } from './Convergence';
import { Legend } from './Legend';
import { SurfacePlot } from './SurfacePlot';
import './simulator.css';

function Parameters({ options, change }: { options: Options; change: (patch: Partial<Options>) => void }) {
  return <>
    <div className="sim-row">
      <span>Particles</span>
      <div className="stepper">
        <button aria-label="Fewer particles" disabled={options.count <= 10} onClick={() => change({ count: options.count - 10 })}><Minus /></button>
        <output aria-label="Particles">{options.count}</output>
        <button aria-label="More particles" disabled={options.count >= 100} onClick={() => change({ count: options.count + 10 })}><Plus /></button>
      </div>
    </div>
    <div className="sim-row">
      <span>Noise</span>
      <div className="segmented" role="group" aria-label="Observation noise">
        {['Off', 'Mild', 'High'].map((level, i) => {
          const noise = [0, .5, 2][i];
          return <button key={level} aria-pressed={noise === options.noise} onClick={() => change({ noise })}>{level}</button>;
        })}
      </div>
    </div>
  </>;
}

export function SDAOSimulator({ request }: { request: number }) {
  const [options, setOptions] = useState(defaults);
  const run = useMemo(() => createRun(options), [options]);
  const [step, setStep] = useState(108);
  const [speed, setSpeed] = useState(1);
  const [playing, setPlaying] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [visible, setVisible] = useState(false);
  const [mode, setMode] = useState<'3d' | '2d'>('3d');
  const [expanded, setExpanded] = useState(false);
  const settings = useRef<HTMLDialogElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const expandButton = useRef<HTMLButtonElement>(null);
  const frame = run[step];
  const isDone = step === STEPS;

  useEffect(() => {
    if (!request) return;
    setStep(0);
    setPlaying(true);
  }, [request]);

  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(stage.current!);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!playing || isDone || !visible) return;
    const timer = window.setInterval(() => {
      if (!document.hidden && !settings.current?.open) setStep(i => Math.min(i + 1, STEPS));
    }, 105 / speed);
    return () => window.clearInterval(timer);
  }, [playing, speed, visible, isDone]);

  useEffect(() => {
    if (!expanded) return;
    const button = expandButton.current!;
    function escape(event: KeyboardEvent) {
      if (event.key === 'Escape') setExpanded(false);
      if (event.key !== 'Tab') return;
      const controls = stage.current!.querySelectorAll<HTMLElement>('button:enabled, select, input, [tabIndex="0"]');
      const first = controls[0], last = controls[controls.length - 1];
      if (document.activeElement === (event.shiftKey ? first : last)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      }
    }
    document.addEventListener('keydown', escape);
    document.body.style.overflow = 'hidden';
    button.focus();
    return () => {
      document.body.style.overflow = '';
      document.removeEventListener('keydown', escape);
      button.focus({ preventScroll: true });
    };
  }, [expanded]);

  function seek(next: number) {
    setPlaying(false);
    setStep(next);
  }
  function change(patch: Partial<Options>) {
    setOptions(prev => ({ ...prev, ...patch }));
    setStep(0);
    setPlaying(true);
  }
  const openSettings = <button aria-label="Simulation settings" className="settings-button" onClick={() => settings.current?.showModal()}><SlidersHorizontal size={20}/></button>;
  const controls = <Parameters options={options} change={change} />;
  const playLabel = isDone ? 'Replay' : playing ? 'Pause' : 'Play';

  return <section className="wrap simulator" id="simulator" aria-labelledby="sim-title">
    <div className="sim-head">
      <h2 id="sim-title" className="section-title">Live simulator</h2>
      {openSettings}
      <label className="objective">
        <span>Objective function</span>
        <span className="select-wrap">
          <select aria-label="Objective function" value={options.benchmark} onChange={e => change({ benchmark: e.target.value })}>
            {BENCHMARK_FUNCTIONS.map(f => <option key={f.id} value={f.id}>
              {f.id === 'shifted-rastrigin' ? 'Shifted Rastrigin' : f.id === 'supply-chain' ? 'Supply chain' : f.name.split(' Function')[0]}
            </option>)}
          </select>
          <ChevronDown />
        </span>
      </label>
    </div>
    <div className="lab">
      <div ref={stage} className={'stage' + (expanded ? ' expanded' : '')}
        role={expanded ? 'dialog' : 'group'} aria-modal={expanded || undefined} aria-label="Objective surface">
        <div className="plot-tools">
          <div className="segmented" role="group" aria-label="Projection">
            <button aria-pressed={mode === '3d'} onClick={() => setMode('3d')}><Box />3D</button>
            <button aria-pressed={mode === '2d'} onClick={() => setMode('2d')}><Layers />2D</button>
          </div>
          <button className="expand-plot" ref={expandButton} aria-label={expanded ? 'Exit expanded view' : 'Expand plot'}
            onClick={() => setExpanded(!expanded)}>{expanded ? <Minimize/> : <Maximize/>}</button>
        </div>
        <div className="surface">
          <SurfacePlot frame={frame} objective={options.benchmark} mode={mode} />
        </div>
        <Legend />
        <div className="playback">
          <button className="primary" title={playLabel} aria-label={playLabel} onClick={() => {
            if (isDone) setStep(0);
            setPlaying(isDone || !playing);
          }}>{playing && !isDone ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}</button>
          <button title="Next iteration" aria-label="Next iteration" disabled={isDone} onClick={() => seek(step + 1)}><StepForward /></button>
          <button title="Reset to start" aria-label="Reset to start" onClick={() => seek(0)}><RotateCcw /></button>
          <input type="range" min="0" max={STEPS} aria-label="Iteration" value={step}
            style={{ backgroundSize: (step / STEPS * 100) + '% 4px, 100% 4px' }} onChange={e => seek(e.target.valueAsNumber)} />
          <span className="iteration">{step} <span>/ {STEPS}</span></span>
          <span className="select-wrap">
            <select value={speed} aria-label="Playback speed" onChange={e => setSpeed(Number(e.target.value))}>
              {[.5, 1, 2, 4].map(v => <option key={v} value={v}>{v}×</option>)}
            </select>
            <ChevronDown />
          </span>
        </div>
      </div>
      <aside aria-label="Simulation data">
        <div className="params">
          <div className="sim-row">
            <h3 className="caption">{options.algorithm === 'SDAO' ? 'Parameters' : options.algorithm}</h3>
            {openSettings}
          </div>
          {controls}
        </div>
        <div className="best">
          <h3 className="caption">Best value</h3>
          <div className="score">{formatValue(frame.best.value)}</div>
          <div className="coords">
            <span><i>x₁</i>{frame.best.x.toFixed(4)}</span>
            <span><i>x₂</i>{frame.best.y.toFixed(4)}</span>
          </div>
        </div>
        <Convergence run={run} step={step} />
      </aside>
    </div>
    <dialog className="settings" ref={settings} aria-labelledby="settings-title">
      <div className="sim-row">
        <h3 id="settings-title">Simulation settings</h3>
        <button aria-label="Close settings" onClick={() => settings.current?.close()}><X /></button>
      </div>
      {controls}
      <label className="sim-row">Model
        <select value={options.algorithm} onChange={e => change({ algorithm: e.target.value as Options['algorithm'] })}>
          <option value="SDAO">SDAO</option>
          <option value="Swarm">Swarm attraction</option>
          <option value="Descent">Gradient descent</option>
        </select>
      </label>
      <p>This two-dimensional demo uses simplified models and normalized scores. Noise affects observations, while the surface stays fixed. See Results for the paper’s benchmarks.</p>
      <dl>
        <dt>Seed</dt><dd>{options.seed}</dd>
        <dt>Mean score</dt><dd>{formatValue(frame.mean)}</dd>
        {options.algorithm === 'SDAO' && <>
          <dt>Diffusion</dt><dd>{frame.diffusion.toFixed(3)}</dd>
          <dt>Memory</dt><dd>{frame.gamma.toFixed(3)}</dd>
          <dt>Reflections</dt><dd>{frame.reflections}</dd>
          <dt>Bound contractions</dt><dd>{frame.contractions}</dd>
        </>}
        {options.algorithm === 'Descent' && <><dt>Step coefficient</dt><dd>{frame.alpha.toFixed(4)}</dd></>}
      </dl>
      <div className="sim-row">
        <button className="link" onClick={() => { setOptions(defaults); seek(108); settings.current?.close(); }}>Restore example</button>
        <button className="primary" onClick={() => { change({ seed: options.seed + 1 }); settings.current?.close(); }}>New run</button>
      </div>
    </dialog>
  </section>;
}
