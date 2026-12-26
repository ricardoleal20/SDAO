// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import test from 'node:test';
import { BENCHMARK_FUNCTIONS } from '../data/sdaoData.ts';
import { createRun, defaults, evaluate, neighborhood, STEPS } from '../simulation.ts';

test('seeking can replay a run without sharing mutable positions between frames', () => {
  const frames = createRun();
  assert.equal(frames.length, STEPS + 1);
  assert.notEqual(frames[1].particles[0], frames[0].particles[0]);
  const { particles, min, max, best } = frames[108];
  assert.ok(neighborhood(particles, particles[33], (max - min) / 4).count >= 2);
  assert.equal(evaluate('rastrigin', best.x, best.y), best.value);
  assert.equal(frames.at(-1).contractions, 14);
  const noisy = { ...defaults, noise: 2, count: 10 };
  const a = createRun(noisy);
  const b = createRun(noisy);
  assert.deepEqual(a[178], b[178]);
  assert.notDeepEqual(a[0], createRun({ ...noisy, seed: 18 })[0]);
});

test('neighborhood excludes the particle itself and the radius boundary', () => {
  const p = { x: 1, y: 1 };
  const swarm = [p, { x: 1.5, y: 1 }, { x: 1, y: 1.5 }, { x: 1, y: 2 }];
  assert.deepEqual(neighborhood(swarm, p, 1), { x: 1.25, y: 1.25, count: 2 });
  assert.deepEqual(neighborhood(swarm, p, .5), { x: 1, y: 1, count: 0 });
});

test('demo objective scaling uses the configured domains', () => {
  assert.ok(evaluate('schwefel', 420.9687, 420.9687) < .00001);
  assert.equal(evaluate('weierstrass', 0, 0), 0);
  assert.ok(evaluate('weierstrass', .001, .001) > 0);
  assert.equal(evaluate('shifted-rastrigin', 1.2, -.8), 0);
});

test('every landscape and comparison model stays bounded with a nonincreasing best', () => {
  for (const { id, bounds } of BENCHMARK_FUNCTIONS) {
    for (const algorithm of ['SDAO', 'Swarm', 'Descent']) {
      const run = createRun({ ...defaults, benchmark: id, algorithm, count: 10 });
      let record = Infinity;
      for (const frame of run) {
        const { min, max, particles, best, mean } = frame;
        assert.ok(Number.isFinite(mean));
        assert.ok(min >= bounds[0] && max <= bounds[1] && max > min);
        for (const { x, y } of particles) {
          assert.ok(x >= min && x <= max && y >= min && y <= max);
          record = Math.min(record, evaluate(id, x, y));
        }
        assert.equal(best.value, record);
      }
    }
  }
});
