/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import { useContext, useEffect, useMemo, useRef, useState } from 'react';
import { PlotPalette } from '../plotColors';
import { ArrowRight, ChevronDown, Minus, Plus } from 'lucide-react';
import { createRun, evaluate, neighborhood, type Frame } from '../simulation';
import './Method.css';

const iteration = 108;
const width = 760;
const height = 522;
const steps = [
  'Find nearby particles',
  'Diffuse away from the crowd',
  'Attract and explore',
  'Check for stagnation',
];

// Rastrigin is separable. Sample the two axes once, then shade the distance to
// the nearest level curve using the local slope. Only the SVG above it animates.
function drawContours(canvas: HTMLCanvasElement, x: number, y: number, scale: number, [red, green, blue]: number[]) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const density = Math.min(2, Math.max(1, Math.ceil(canvas.clientWidth * devicePixelRatio / width)));
  canvas.width = width * density;
  canvas.height = height * density;
  const image = ctx.createImageData(canvas.width, canvas.height);
  const axis = (size: number, center: number, direction: number) =>
    Array.from({ length: size }, (_, i) => {
      const u = center + direction * (i - size / 2) / (scale * density);
      const slope = (2 * u + 20 * Math.PI * Math.sin(2 * Math.PI * u)) / scale;
      return { value: evaluate('rastrigin', u, 0), slopeSquared: slope * slope };
    });
  const xs = axis(canvas.width, x, 1);
  const ys = axis(canvas.height, y, -1);
  let index = 0;
  for (const row of ys) {
    for (const col of xs) {
      const z = row.value + col.value;
      const level = Math.round(z / 1.65);
      const slope = Math.sqrt(row.slopeSquared + col.slopeSquared);
      const distance = Math.abs(z - level * 1.65) / Math.max(0.001, slope);
      const major = level % 4 === 0;
      const line = Math.max(0, 1 - distance / (major ? 1.26 : 1.04));
      image.data[index++] = red;
      image.data[index++] = green;
      image.data[index++] = blue;
      image.data[index++] = 255 * (line * (major ? 0.97 : 0.54) + 0.012 + 0.09 * z / 42);
    }
  }
  ctx.putImageData(image, 0, 0);
}

function Arrow({ dx, dy }: { dx: number; dy: number }) {
  const length = Math.hypot(dx, dy);
  if (!length) return null;
  const path = `M0 0H${length}m-15 -10l15 10-15 10`;
  return (
    <g transform={`rotate(${Math.atan2(dy, dx) * 180 / Math.PI})`}>
      <g className="method-arrow" strokeLinecap="round" strokeLinejoin="round" fill="none">
        <path d={path} stroke="var(--paper)" strokeWidth="10" />
        <path d={path} stroke="var(--ink)" strokeWidth="4" />
      </g>
    </g>
  );
}

function diagramData(frame: Frame) {
  const { particles, best, min, max, diffusion } = frame;
  const radius = (max - min) / 4;
  // Floating-point differences across JS engines can change the run. Prefer
  // the illustrated particle, provided it has neighbors and a visible push.
  const hasPush = (q: Frame['particles'][number]) => {
    const c = neighborhood(particles, q, radius);
    return c.count >= 2 && Math.hypot(q.x - c.x, q.y - c.y) > 0.06;
  };
  const preferred = particles[33];
  const p = hasPush(preferred) ? preferred : particles.find(hasPush) ?? preferred;
  const center = neighborhood(particles, p, radius);
  const dx = p.x - center.x;
  const dy = p.y - center.y;
  const push = center.count >= 2 ? 0.8 * diffusion / (Math.hypot(dx, dy) || 1) : 0;
  return {
    particles, p, best, center, radius, midpoint: (max + min) / 2,
    diffusion: { x: dx * push, y: dy * push },
    attraction: {
      x: 0.35 * (best.x - p.x) + 0.4 * frame.gamma * (p.bx - p.x),
      y: 0.35 * (best.y - p.y) + 0.4 * frame.gamma * (p.by - p.y),
    },
  };
}

type Example = ReturnType<typeof diagramData>;

function Diagram({ step, example }: { step: number; example: Example }) {
  const { contours } = useContext(PlotPalette);
  const canvas = useRef<HTMLCanvasElement>(null);
  const { particles, p, center, best, midpoint, radius, diffusion, attraction } = example;
  const nearby = step < 2;
  // Frame both attraction targets even when a particle remembers a point
  // outside the contracted search bounds.
  const left = Math.min(p.x, p.bx, best.x);
  const right = Math.max(p.x, p.bx, best.x);
  const top = Math.max(p.y, p.by, best.y);
  const bottom = Math.min(p.y, p.by, best.y);
  const fit = Math.min(415, (width - 105) / (right - left), (height - 105) / (top - bottom));
  const scale = nearby ? 415 : step === 2 ? fit : 245;
  const originX = nearby ? p.x : step === 2 ? (left + right) / 2 : midpoint;
  const originY = nearby ? p.y : step === 2 ? (top + bottom) / 2 : midpoint;
  const x = (v: number) => (v - p.x) * scale;
  const y = (v: number) => (p.y - v) * scale;
  const vector = step === 1 ? diffusion : attraction;

  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    let drawn = false;
    const observer = new IntersectionObserver(([entry]) => {
      element.classList.toggle('in-view', entry.isIntersecting);
      if (!drawn && entry.isIntersecting) {
        drawContours(element, originX, originY, scale, contours);
        drawn = true;
      }
    }, { threshold: 0.1 });
    observer.observe(element);
    return () => observer.disconnect();
  }, [originX, originY, scale, contours]);

  return (
    // On narrow screens CSS places the diagram directly below the active heading.
    <figure className="method-figure" style={{ order: step * 3 + 1 }}>
      <div className="method-map" role="img" aria-label={steps[step] + ' on Rastrigin at iteration ' + iteration}>
        <canvas ref={canvas} aria-hidden="true" />
        <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
          <g transform={`translate(${width / 2 - x(originX)} ${height / 2 - y(originY)})`} key={step}>
            {nearby && <circle className="method-radius" r={radius * scale} fill="var(--highlight)" stroke="var(--ink)" strokeWidth={2} strokeDasharray="6 6" />}
            {particles.map((q, i) => {
              if (q === p) return null;
              const neighbor = nearby && Math.hypot(q.x - p.x, q.y - p.y) < radius;
              return <circle key={i} cx={x(q.x)} cy={y(q.y)} r={neighbor ? 7.5 : 5.5}
                fill={neighbor ? 'var(--orange)' : '#ecb484'} stroke="var(--paper)" strokeWidth="2" />;
            })}
            {step === 0 && <line className="method-arrow" x2={radius * scale} stroke="currentColor" strokeWidth="3" />}
            {step === 1 && <>
              <line x2={x(center.x)} y2={y(center.y)} stroke="currentColor" strokeWidth="2" strokeDasharray="4 4" />
              <path transform={`translate(${x(center.x)} ${y(center.y)})`} d="M-9 0H9M0 -9V9" stroke="currentColor" strokeWidth="3" />
            </>}
            {step === 2 && <>
              <line x2={x(best.x)} y2={y(best.y)} stroke="var(--blue)" strokeDasharray="5 4" strokeWidth="2" />
              <line x2={x(p.bx)} y2={y(p.by)} stroke="currentColor" strokeDasharray="5 4" strokeWidth="2" />
              <circle cx={x(best.x)} cy={y(best.y)} r="10" fill="var(--blue)" stroke="var(--paper)" strokeWidth="3" />
              <circle cx={x(p.bx)} cy={y(p.by)} r="9" fill="var(--paper)" stroke="currentColor" strokeWidth="3" />
            </>}
            {(step === 1 || step === 2) && <Arrow dx={vector.x * scale} dy={-vector.y * scale} />}
            {step === 3 && <>
              <Arrow dx={2 * x(midpoint)} dy={2 * y(midpoint)} />
              <circle cx={x(midpoint)} cy={y(midpoint)} r="8" fill="var(--paper)" stroke="currentColor" strokeWidth="3" />
              <circle cx={2 * x(midpoint)} cy={2 * y(midpoint)} r="10" fill="var(--blue)" stroke="var(--paper)" strokeWidth="3" />
            </>}
            <circle r="12" fill="var(--ink)" stroke="var(--paper)" strokeWidth="2" />
            <circle r="8" fill="var(--orange)" />
          </g>
        </svg>
      </div>
      <figcaption>
        <span><i className="method-selected" />{step === 3 ? 'Trial position' : 'Selected particle'}</span>
        {nearby && <span><i />Neighbors</span>}
        {step === 0 && <span><i className="method-dash" />Search radius</span>}
        {step === 1 && <span><Plus size={19} aria-hidden />Local center</span>}
        {step >= 2 && <>
          <span><i className="method-ring" />{step === 2 ? 'Personal best' : 'Midpoint'}</span>
          <span><i className="method-best" />{step === 2 ? 'Swarm best' : 'Opposite point'}</span>
        </>}
        {(step === 1 || step === 2) && <span><ArrowRight size={23} aria-hidden />{step === 1 ? 'Diffusion push' : 'Net pull'}</span>}
      </figcaption>
    </figure>
  );
}

function explanations({ center, radius, p }: Example) {
  return [
    {
      body: <>
        <p>Each particle looks for neighbors within a quarter of the current search width. Here the radius is {radius.toFixed(3)} units.</p>
        <p>The bright dots fall inside that circle. As the search bounds contract, the circle shrinks too.</p>
      </>,
      equation: 'r = (upper − lower) / 4',
      note: 'A particle at y counts as a neighbor of another particle at x when ‖y − x‖ < r.',
    },
    {
      body: <>
        <p>The selected particle has {center.count} neighbors inside the dashed circle. The cross marks their average position.</p>
        <p>Diffusion pushes the particle away from that center. The arrow shows this push before attraction and random motion are added.</p>
      </>,
      equation: 'g = 0.8 D (x − c) / ‖x − c‖',
      note: 'D sets the diffusion strength. The push is zero if fewer than two neighbors are present or the particle x coincides with their center c.',
    },
    {
      body: <>
        <p>Two points pull the particle back toward promising regions. The hollow dot marks its own best position and the blue dot marks the best found by the swarm.</p>
        <p>The arrow combines those pulls. A random offset then lets the particle explore nearby positions.</p>
      </>,
      equation: 'a = 0.35 (b − x) + 0.4 γ (p − x)',
      note: 'The simulator adds attraction a to the diffusion push and a random offset. The memory coefficient γ weights the personal best p against the swarm best b.',
    },
    {
      body: <>
        <p>After nine steps without improvement, a particle may try the opposite side of the search region. The longer it stalls, the more likely this becomes.</p>
        <p>The selected particle has gone {p.stagnation} {p.stagnation === 1 ? 'step' : 'steps'} without improving. The diagram shows how a reflection would move a trial point across the midpoint.</p>
      </>,
      equation: 'P(s) = 1 − exp(−0.075 s), s > 8',
      note: 'The probability is zero for s ≤ 8. Otherwise the simulator reflects the trial point across the midpoint with probability P, then clips it to the bounds.',
    },
  ];
}

export function Method() {
  const example = useMemo(() => diagramData(createRun()[iteration]), []);
  const [step, setStep] = useState(1);
  const [open, setOpen] = useState(true);
  const content = explanations(example);

  return (
    <section className="wrap method" id="method" aria-labelledby="method-heading">
      <div className="method-heading">
        <h2 className="section-title" id="method-heading">How particles move</h2>
        <div>Rastrigin <span>Iteration {iteration}</span></div>
      </div>
      <div className="method-body" data-open={open}>
        <div className="method-steps">
          {steps.map((title, index) => {
            const active = open && index === step;
            const id = 'method-' + index;
            return (
              <div className="method-step" key={id}>
                <h3 style={{ order: index * 3 }}>
                  <button aria-expanded={active} aria-controls={id} onClick={event => {
                    const button = event.currentTarget;
                    if (!active && window.matchMedia('(max-width: 850px)').matches) {
                      requestAnimationFrame(() => {
                        if (button.getBoundingClientRect().top < 70) button.scrollIntoView({ block: 'start' });
                      });
                    }
                    setOpen(!active);
                    setStep(index);
                  }}>
                    <span>0{index + 1}</span>{title}
                    {active ? <Minus aria-hidden /> : <Plus aria-hidden />}
                  </button>
                </h3>
                <div id={id} hidden={!active} className="method-copy" style={{ order: index * 3 + 2 }}>
                  {content[index].body}
                  <details>
                    <summary><span>Show equation</span><span>Hide equation</span><ChevronDown size={16} aria-hidden /></summary>
                    <div className="method-equation">{content[index].equation}</div>
                    <p>{content[index].note}</p>
                  </details>
                </div>
              </div>
            );
          })}
        </div>
        <Diagram step={step} example={example} />
      </div>
    </section>
  );
}
