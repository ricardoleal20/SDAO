// SPDX-License-Identifier: Apache-2.0
import { BENCHMARK_FUNCTIONS, evaluateFunction2D as evaluate } from './data/sdaoData.ts';

export { evaluate };
export const STEPS = 300;
export interface Options {
  benchmark: string;
  count: number;
  noise: number;
  seed: number;
  algorithm: 'SDAO' | 'Swarm' | 'Descent';
}
export const defaults: Options = {
  benchmark: 'rastrigin', count: 50, noise: 0, seed: 29, algorithm: 'SDAO',
};
type Point = { x: number; y: number };
export interface Particle extends Point {
  bx: number;
  by: number;
  value: number;
  stagnation: number;
}
export interface Frame {
  iteration: number;
  particles: Particle[];
  min: number;
  max: number;
  best: Point & { value: number };
  mean: number;
  alpha: number;
  gamma: number;
  diffusion: number;
  reflections: number;
  contractions: number;
}

// Mulberry32 keeps the walkthrough and the interactive timeline reproducible.
function generator(seed: number) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let z = Math.imul(seed ^ seed >>> 15, 1 | seed);
    z ^= z + Math.imul(z ^ z >>> 7, 61 | z);
    return ((z ^ z >>> 14) >>> 0) / 4294967296;
  };
}

export function neighborhood(particles: Point[], point: Point, radius: number) {
  let x = 0, y = 0, count = 0;
  for (const other of particles) {
    if (point === other) continue;
    const dx = point.x - other.x, dy = point.y - other.y;
    if (dx * dx + dy * dy < radius * radius) {
      x += other.x;
      y += other.y;
      count++;
    }
  }
  return count ? { x: x / count, y: y / count, count } : { ...point, count };
}

// This is the site's two-dimensional teaching model. The research solver lives
// outside ui_summary. Record each step once, so seeking never rerolls a swarm.
function simulate({ benchmark, noise, seed, count, algorithm }: Options): Frame[] {
  const landscape = BENCHMARK_FUNCTIONS.find(f => f.id === benchmark);
  if (!landscape) throw new RangeError('Unknown landscape');
  const [low, high] = landscape.bounds;
  const random = generator(seed);
  const measure = (x: number, y: number) => {
    const perturbation = noise ? (random() - .5) * 2 * Math.sqrt(noise) : 0;
    return Math.max(0, evaluate(benchmark, x, y) + perturbation);
  };
  let min = low, max = high;
  let best = { x: 0, y: 0, value: Infinity };
  let reflections = 0, contractions = 0;
  let alpha = .08, gamma = .646, diffusion = 3.95;
  const particles = Array.from({ length: count }, () => {
    const x = min + random() * (max - min), y = min + random() * (max - min);
    const value = measure(x, y);
    if (value < best.value) best = { x, y, value };
    return { x, y, bx: x, by: y, value, stagnation: 0 };
  });
  const frames: Frame[] = [];
  function record(iteration: number, mean: number) {
    frames.push({
      iteration, mean, particles: particles.map(p => ({ ...p })), best,
      min, max, diffusion, gamma, alpha, reflections, contractions,
    });
  }
  record(0, particles.reduce((sum, p) => sum + p.value, 0) / count);
  for (let step = 1; step <= STEPS; step++) {
    const target = best;
    const stalls = particles.reduce((sum, p) => sum + p.stagnation, 0);
    alpha = .08 * Math.exp(-Math.log(10) * step / STEPS);
    gamma = Math.min(.95, .646 * (1 + stalls / (count * STEPS)));
    diffusion = Math.max(.05, 3.95 * Math.exp(-.02 * step) * 1.15);
    const jitter = () => (random() - .5) * Math.sqrt(diffusion) * 1.5;
    let sum = 0;

    // As in the original browser demo neighbors use the latest positions,
    // while the global attraction target is fixed for the whole iteration.
    for (const p of particles) {
      let { x, y } = p;
      if (algorithm === 'Descent') {
        const h = .05;
        const gx = (measure(x + h, y) - measure(x - h, y)) / (2 * h);
        const gy = (measure(x, y + h) - measure(x, y - h)) / (2 * h);
        x -= alpha * 10 * gx;
        y -= alpha * 10 * gy;
      } else if (algorithm === 'Swarm') {
        const own = .5 * random(), shared = .7 * random();
        x += own * (p.bx - x) + shared * (target.x - x);
        y += own * (p.by - y) + shared * (target.y - y);
      } else {
        const center = neighborhood(particles, p, (max - min) * .25);
        const dx = x - center.x, dy = y - center.y;
        const push = center.count >= 2 ? .8 * diffusion / (Math.hypot(dx, dy) || 1) : 0;
        x = x + push * dx + .35 * (target.x - x) + .4 * gamma * (p.bx - x) + jitter();
        y = y + push * dy + .35 * (target.y - y) + .4 * gamma * (p.by - y) + jitter();
        if (p.stagnation > 8 && random() < 1 - Math.exp(-.075 * p.stagnation)) {
          x = min + max - x;
          y = min + max - y;
          p.stagnation = 0;
          reflections++;
        }
      }
      p.x = Math.max(min, Math.min(max, x));
      p.y = Math.max(min, Math.min(max, y));
      const value = measure(p.x, p.y);
      sum += value;
      if (value < p.value) {
        p.bx = p.x;
        p.by = p.y;
        p.value = value;
        p.stagnation = 0;
      } else {
        p.stagnation++;
      }
      if (value < best.value) best = { x: p.x, y: p.y, value };
    }
    // Record positions against the bounds used for this step. The smaller
    // square takes effect on the next iteration and must retain both coordinates.
    record(step, sum / count);
    if (algorithm === 'SDAO' && step % 10 === 0 && step < 150) {
      const radius = (max - min) * .425;
      min = Math.max(low, Math.min(best.y, best.x - radius));
      max = Math.min(high, Math.max(best.y, best.x + radius));
      contractions++;
    }
  }
  return frames;
}

let reference: Frame[] | undefined;
export function createRun(options: Options = defaults) {
  if (options === defaults) return reference ??= simulate(defaults);
  return simulate(options);
}
