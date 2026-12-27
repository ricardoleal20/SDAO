/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import React, { useContext, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { PlotPalette, type PlotColors } from '../plotColors';
import { evaluate, type Frame } from '../simulation';

type Props = { frame: Frame; objective: string; mode: '2d' | '3d' };
type Context = CanvasRenderingContext2D;
type Point = { x: number; y: number };
const home = { yaw: 0.597, tilt: 0.365, zoom: 1 };
type Camera = typeof home;
const clamp = (v: number, min: number, max: number) => Math.max(min, Math.min(v, max));

// Sample once per search domain. Both projections and the moving dots use the
// same noise-free surface, even when the optimizer observes noisy measurements.
const N = 216;
const stride = N + 1;
function sample(objective: string, min: number, max: number) {
  const mid = (min + max) / 2;
  const radius = (max - min) * 0.575;
  const coord = (i: number) => mid + radius * (i * 2 / N - 1);
  const values = new Float32Array(stride * stride);
  let lo = Infinity, hi = -Infinity;
  for (let j = 0; j <= N; j++) {
    for (let i = 0; i <= N; i++) {
      const z = evaluate(objective, coord(i), coord(j));
      values[j * stride + i] = z;
      lo = Math.min(lo, z);
      hi = Math.max(hi, z);
    }
  }
  const span = hi - lo || 1;
  for (let i = 0; i < values.length; i++) values[i] = (values[i] - lo) / span;

  function height(x: number, y: number) {
    const u = (x + 1) * N / 2, v = (y + 1) * N / 2;
    const i = Math.min(N - 1, Math.floor(u)), j = Math.min(N - 1, Math.floor(v));
    const a = j * stride + i, dx = u - i, dy = v - j;
    return (1 - dy) * (values[a] * (1 - dx) + values[a + 1] * dx)
      + dy * (values[a + stride] * (1 - dx) + values[a + stride + 1] * dx);
  }
  const base = 10 ** Math.floor(Math.log10(radius));
  const unit = [5, 2, 1, .5].map(k => k * base)
    .find(k => k + Math.abs(Math.round(mid / k) * k - mid) <= radius)!;
  const center = Math.round(mid / unit);
  const ticks = [center - 1, center, center + 1].map(i => ({
    pos: (i * unit - mid) / radius,
    label: String(Number((i * unit).toPrecision(5))).replace('-', '−'),
  }));
  return { mid, radius, values, height, ticks };
}
type Field = ReturnType<typeof sample>;

function segment(ctx: Context, a: Point, b: Point) {
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
}

function drawSurface(ctx: Context, field: Field, w: number, h: number, camera: Camera, moving: boolean, colors: PlotColors) {
  const { yaw, tilt } = camera;
  const c = Math.cos(yaw), s = Math.sin(yaw), extent = Math.abs(c) + Math.abs(s);
  const depth = tilt / extent, rise = 1 - tilt;
  const compact = w < 500;
  const floor = tilt + .045;
  let top = 0;
  for (let j = 0; j <= N; j++) {
    for (let i = 0; i <= N; i++) {
      const v = s * (2 * i / N - 1) + c * (2 * j / N - 1);
      top = Math.min(top, v * depth - field.values[j * stride + i] * rise);
    }
  }
  const sy = h * .865 / (floor - top);
  const project = (x: number, y: number, z: number) => ({
    x: w * (.5 + .47 * (c * x - s * y) / extent),
    y: h * .9 + sy * ((s * x + c * y) * depth - rise * z - floor),
  });
  const ground = (x: number, y: number) => project(x, y, -.045 / rise);
  ctx.setLineDash([1, 4]);
  ctx.beginPath();
  for (let i = -6; i <= 6; i++) {
    const u = i / 6;
    segment(ctx, ground(u, -1), ground(u, 1));
    segment(ctx, ground(-1, u), ground(1, u));
  }
  ctx.strokeStyle = colors.grid;
  ctx.lineWidth = compact ? .7 : .9;
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.textAlign = 'center';
  const size = compact ? 10 : 13;
  for (const axis of [0, 1]) {
    // Only label edges facing the viewer, skipping end ticks when foreshortened.
    const sign = (axis ? s : c) >= 0 ? 1 : -1;
    const dx = axis ? sign * c : -sign * s;
    const edge = (t: number) => axis ? ground(sign, t) : ground(t, sign);
    ctx.font = size + 'px monospace';
    ctx.fillStyle = colors.tick;
    for (const { pos, label } of field.ticks) {
      const p = edge(pos);
      const half = ctx.measureText(label).width / 2 + 1;
      if (Math.abs(pos) > .45 && (Math.abs(dx) > .94 || p.y > .884 * h)) continue;
      ctx.fillText(label, clamp(p.x + size * dx, half, w - half), p.y + size * 1.25);
    }
    const p = edge(axis ? -.43 : .43);
    ctx.font = 'italic ' + (compact ? 16 : 22) + 'px "Times New Roman", serif';
    ctx.fillStyle = colors.axis;
    ctx.fillText(axis ? 'x₂' : 'x₁', p.x + size * dx * 2.4, p.y + size * 2.3);
  }

  // Rotate the traversal by whole quadrants so strips are always painted
  // back-to-front. Each strip is a single opaque ribbon with a fine ink edge.
  const q = Math.round(yaw / (Math.PI / 2)) * Math.PI / 2;
  const a = Math.round(Math.cos(q)), b = Math.round(Math.sin(q));
  // Use a lighter mesh during a drag, then restore the full engraving.
  const step = moving ? 6 : compact ? 3 : 2;
  const dx = moving ? 2 : 1;
  let previous: Point[] = [];
  const tint = colors.shades;
  for (let j = 0; j <= N; j += step) {
    const row: Point[] = [];
    const v = j - N / 2;
    const offset = (v * b + N / 2) + (v * a + N / 2) * stride;
    for (let i = 0; i <= N; i += dx) {
      const u = i - N / 2;
      const z = field.values[offset + u * (a - b * stride)];
      row.push(project((u * a + v * b) * 2 / N, (v * a - u * b) * 2 / N, z));
    }
    if (previous.length) {
      const shade = ctx.createLinearGradient(row[0].x, 0, row[N / dx].x, 0);
      for (let i = 0; i <= N / dx; i += 12) {
        const slope = (row[i].y - previous[i].y) * N / (step * sy);
        shade.addColorStop(i * dx / N, tint[clamp(Math.round(5 + slope * 2), 0, 31)]);
      }
      ctx.beginPath();
      for (const p of previous) ctx.lineTo(p.x, p.y);
      for (let i = N / dx; i >= 0; i--) ctx.lineTo(row[i].x, row[i].y);
      ctx.closePath();
      ctx.fillStyle = shade;
      ctx.fill();
      ctx.beginPath();
      for (let i = 0; i <= N / dx; i += 4) segment(ctx, previous[i], row[i]);
      ctx.strokeStyle = colors.crosshatch;
      ctx.lineWidth = compact ? .4 : .62;
      ctx.stroke();
    }
    ctx.beginPath();
    for (const p of row) ctx.lineTo(p.x, p.y);
    ctx.strokeStyle = colors.mesh;
    ctx.lineWidth = compact ? .84 : 1.16;
    ctx.stroke();
    previous = row;
  }

  // Fade particles behind a ridge instead of losing the swarm when it
  // converges into a valley. Sample the camera ray up to the domain edge.
  return (x: number, y: number) => {
    const z = field.height(x, y);
    const point = project(x, y, z);
    for (let t = 2 / N; t < 3; t += 2 / N) {
      const u = x + s * t, v = y + c * t;
      if (Math.abs(u) > 1 || Math.abs(v) > 1) break;
      if ((field.height(u, v) - z) * rise > t * depth + 4 / sy) return { ...point, opacity: .27 };
    }
    return { ...point, opacity: 1 };
  };
}

function drawContours(ctx: Context, field: Field, w: number, h: number, colors: PlotColors) {
  const side = Math.min(w - 58, h - 40);
  const left = (w - side) / 2, top = 9;
  const project = (x: number, y: number) => ({
    x: left + (x + 1) * side / 2, y: top + (1 - y) * side / 2,
    opacity: 1,
  });
  const bands = new Path2D(), major = new Path2D();
  // Interpolate contour crossings on each edge of the sampled grid.
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const k = j * stride + i;
      const v = field.values;
      const z = [v[k], v[k + 1], v[k + stride + 1], v[k + stride]];
      const end = Math.max(...z) * 16;
      for (let level = Math.floor(Math.min(...z) * 16) + 1; level <= end; level++) {
        const path = level % 4 ? bands : major;
        const h = level / 16;
        let penDown = false;
        for (let e = 0; e < 4; e++) {
          const a = z[e], b = z[(e + 1) % 4];
          if ((a < h) === (b < h)) continue;
          const t = (h - a) / (b - a);
          const dx = [t, 1, 1 - t, 0][e], dy = [0, t, 1, 1 - t][e];
          const p = project(2 * (i + dx) / N - 1, 2 * (j + dy) / N - 1);
          if (penDown) path.lineTo(p.x, p.y);
          else path.moveTo(p.x, p.y);
          penDown = !penDown;
        }
      }
    }
  }
  ctx.fillStyle = colors.plane;
  ctx.fillRect(left, top, side, side);
  ctx.strokeStyle = colors.minor;
  ctx.lineWidth = .85;
  ctx.stroke(bands);
  ctx.strokeStyle = colors.major;
  ctx.lineWidth = 1.3;
  ctx.stroke(major);
  ctx.fillStyle = colors.tick;
  ctx.font = (w < 500 ? '10' : '13') + 'px monospace';
  for (const { pos, label } of field.ticks) {
    ctx.textAlign = 'right';
    ctx.fillText(label, left - 8, project(0, pos).y + 4);
    ctx.textAlign = 'center';
    ctx.fillText(label, project(pos, 0).x, top + side + 18);
  }
  ctx.font = 'italic 18px serif';
  ctx.fillText('x₁', left + side + 16, top + side + 17);
  ctx.fillText('x₂', left - 16, top + 5);
  return project;
}

function prepare(canvas: HTMLCanvasElement, w: number, h: number, zoom: number) {
  const ratio = Math.min(2.5, Math.max(1.5, window.devicePixelRatio));
  if (canvas.width !== Math.round(w * ratio)) canvas.width = Math.round(w * ratio);
  if (canvas.height !== Math.round(h * ratio)) canvas.height = Math.round(h * ratio);
  // Prefer software rasterization for the many small, overlapping line paths.
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.translate(w / 2, h / 2);
  ctx.scale(zoom, zoom);
  ctx.translate(-w / 2, -h / 2);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  return ctx;
}

export function SurfacePlot({ frame, objective, mode }: Props) {
  const colors = useContext(PlotPalette);
  const viewport = useRef<HTMLDivElement>(null);
  const ground = useRef<HTMLCanvasElement>(null);
  const dots = useRef<HTMLCanvasElement>(null);
  const [camera, setCamera] = useState(home);
  const [moving, setMoving] = useState(false);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const project = useRef<ReturnType<typeof drawSurface>>(null);
  const previous = useRef<Props>(null);
  const pointers = useRef(new Map<number, Point>());
  const field = useMemo(() => sample(objective, frame.min, frame.max), [objective, frame.min, frame.max]);

  useLayoutEffect(() => {
    const observer = new ResizeObserver(([{ contentRect }]) => {
      setSize({ w: contentRect.width, h: contentRect.height });
    });
    observer.observe(ground.current!);
    return () => observer.disconnect();
  }, []);

  // Keep the objective on its own layer. Playback only repaints the particles.
  useLayoutEffect(() => {
    const { w, h } = size;
    if (w < 60 || h < 60) return;
    const ctx = prepare(ground.current!, w, h, camera.zoom);
    project.current = mode === '3d'
      ? drawSurface(ctx, field, w, h, camera, moving, colors)
      : drawContours(ctx, field, w, h, colors);
  }, [size, field, mode, camera, moving, colors]);

  useLayoutEffect(() => {
    const { w, h } = size;
    const toScreen = project.current;
    if (!toScreen || w < 60 || h < 60) return;
    const last = previous.current;
    previous.current = { frame, objective, mode };
    const animate = last?.objective === objective && last.mode === mode
      && last.frame.iteration + 1 === frame.iteration
      && last.frame.particles.length === frame.particles.length
      && !matchMedia('(prefers-reduced-motion: reduce)').matches;
    const start = performance.now();
    let raf: number;

    function paint(now: number) {
      const ctx = prepare(dots.current!, w, h, camera.zoom);
      const t = animate ? clamp((now - start) / 75, 0, 1) : 1;
      const r = (w < 500 ? 3.6 : 5.9) / Math.sqrt(camera.zoom);
      frame.particles.forEach((particle, index) => {
        const p = t < 1 ? last!.frame.particles[index] : particle;
        const x = (p.x + (particle.x - p.x) * t - field.mid) / field.radius;
        const y = (p.y + (particle.y - p.y) * t - field.mid) / field.radius;
        if (Math.abs(x) > 1 || Math.abs(y) > 1) return;
        const { x: u, y: v, opacity } = toScreen(x, y);
        ctx.globalAlpha = opacity;
        const cy = mode === '3d' ? v - r * .65 : v;
        const fill = ctx.createRadialGradient(u - .3 * r, cy - .5 * r, 0, u, cy, r);
        fill.addColorStop(0, '#ffb33f');
        fill.addColorStop(.5, '#ff8205');
        fill.addColorStop(1, '#f25b00');
        ctx.beginPath();
        ctx.arc(u, cy, r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = colors.rim;
        ctx.stroke();
      });
      if (t < 1) raf = requestAnimationFrame(paint);
    }
    paint(start);
    return () => cancelAnimationFrame(raf);
  }, [frame, mode, objective, field, size, camera, moving, colors]);

  function change(yaw = 0, tilt = 0, zoom = 1) {
    setCamera(old => ({
      yaw: old.yaw + yaw,
      tilt: clamp(old.tilt + tilt, .17, .8),
      zoom: clamp(old.zoom * zoom, .75, 2.5),
    }));
  }
  // Scrolling over an unfocused plot must still move the page. At either zoom
  // limit, subsequent wheel events in the same direction also pass through.
  useLayoutEffect(() => {
    const node = viewport.current!;
    function wheel(e: WheelEvent) {
      if (node !== document.activeElement || e.ctrlKey || e.metaKey || !e.deltaY) return;
      const delta = clamp(e.deltaY * (e.deltaMode === 0 ? 1 : 16), -150, 150);
      if (delta > 0 ? camera.zoom <= .75 : camera.zoom >= 2.5) return;
      e.preventDefault();
      change(0, 0, Math.exp(-delta * .0015));
    }
    node.addEventListener('wheel', wheel, { passive: false });
    return () => node.removeEventListener('wheel', wheel);
  }, [camera.zoom]);

  function move(e: React.PointerEvent<HTMLDivElement>) {
    const map = pointers.current;
    const prev = map.get(e.pointerId);
    if (!prev) return;
    const next = { x: e.clientX, y: e.clientY };
    map.set(e.pointerId, next);
    if (mode === '3d') setMoving(true);
    if (map.size === 2) {
      const other = [...map.values()].find(p => p !== next)!;
      const distance = (p: Point) => Math.hypot(p.x - other.x, p.y - other.y);
      change(0, 0, distance(next) / Math.max(1, distance(prev)));
    } else if (mode === '3d') change((next.x - prev.x) / 150, (next.y - prev.y) / 260);
  }
  function keys(e: React.KeyboardEvent) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === '+' || e.key === '=') change(0, 0, 1.2);
    else if (e.key === '-') change(0, 0, 1 / 1.2);
    else if (e.key === 'Home' || e.key === '0') setCamera(home);
    else if (mode === '3d' && e.key === 'ArrowLeft') change(-.12);
    else if (mode === '3d' && e.key === 'ArrowRight') change(.12);
    else if (mode === '3d' && e.key === 'ArrowUp') change(0, .05);
    else if (mode === '3d' && e.key === 'ArrowDown') change(0, -.05);
    else return;
    e.preventDefault();
  }

  const help = (mode === '3d' ? 'Drag or use arrows to rotate. ' : '')
    + 'Click and scroll, pinch or press + and − to zoom. Double-click or press Home to reset.';
  const layer: React.CSSProperties = { position: 'absolute', inset: 0, width: '100%', height: '100%' };
  return (
    <div ref={viewport} role="group" tabIndex={0} aria-label={objective + ' ' + mode + ' objective surface. ' + help}
      title={help} onDoubleClick={() => setCamera(home)} onKeyDown={keys}
      onPointerDown={e => {
        e.currentTarget.setPointerCapture(e.pointerId);
        pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }}
      onPointerMove={move} onLostPointerCapture={e => {
        pointers.current.delete(e.pointerId);
        if (!pointers.current.size) setMoving(false);
      }}
      style={{ position: 'relative', width: '100%', height: '100%', touchAction: 'pan-y',
        cursor: mode === '3d' ? 'grab' : 'default', userSelect: 'none' }}>
      <canvas ref={ground} style={layer} aria-hidden="true" />
      <canvas ref={dots} style={layer} aria-hidden="true" />
    </div>
  );
}
