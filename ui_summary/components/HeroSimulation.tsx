/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import { useContext, useEffect, useRef } from 'react';
import { PlotPalette } from '../plotColors';

// Projected cross-sections of the cover illustration in a 1440 × 760 viewBox.
// The quantitative benchmark surfaces are rendered separately in the simulator.
// prettier-ignore
const RIDGES = [
  [0,776, 325,686, 440,565, 525,440, 605,412, 691,347, 767,300, 849,266, 909,239, 967,210, 1011,221, 1066,181, 1119,148, 1209,16, 1258,130, 1304,166, 1357,141, 1419,186, 1440,198],
  [0,776, 324,686, 436,575, 511,455, 605,420, 716,341, 795,308, 882,173, 921,240, 965,260, 1028,278, 1108,229, 1200,120, 1265,212, 1310,222, 1360,185, 1440,211],
  [0,776, 315,688, 425,572, 528,464, 608,427, 729,366, 805,350, 888,246, 968,300, 1051,327, 1141,285, 1218,237, 1301,251, 1383,224, 1440,202],
  [0,776, 298,681, 416,593, 519,496, 617,423, 712,401, 782,402, 884,314, 974,340, 1065,393, 1132,368, 1254,258, 1316,272, 1387,245, 1440,213],
  [0,775, 275,680, 410,599, 505,512, 608,431, 690,445, 788,473, 863,427, 935,345, 1072,398, 1151,360, 1200,331, 1303,375, 1440,305],
  [0,771, 269,682, 418,608, 536,491, 621,375, 680,443, 782,480, 858,499, 955,398, 1030,432, 1111,410, 1187,300, 1240,365, 1335,390, 1440,418],
  [0,770, 277,686, 409,607, 524,521, 610,477, 674,509, 737,565, 847,585, 929,500, 980,467, 1056,488, 1139,439, 1190,381, 1264,433, 1358,461, 1440,502],
  [0,774, 276,693, 421,651, 518,589, 623,530, 704,547, 793,590, 851,607, 907,564, 958,516, 1053,538, 1144,490, 1218,460, 1290,469, 1370,491, 1440,523],
  [0,780, 310,706, 468,669, 595,595, 701,581, 785,605, 847,620, 909,603, 980,579, 1094,606, 1219,523, 1323,498, 1440,555],
  [0,790, 288,738, 455,704, 555,680, 651,646, 741,636, 830,681, 925,665, 1028,629, 1156,638, 1247,607, 1351,553, 1440,591],
  [0,815, 259,752, 502,731, 657,710, 853,757, 1052,702, 1183,682, 1349,622, 1440,650],
  [0,850, 328,802, 695,791, 957,796, 1251,745, 1440,761],
];

// prettier-ignore
const TRAILS = [
  [1340,196, 1312,249, 1278,263, 1241,311, 1179,332, 1127,355, 1053,394, 995,411, 929,502, 864,545, 856,596],
  [722,445, 752,464, 788,503, 835,520, 854,550, 856,596],
];

// Catmull–Rom interpolation along a profile or between profiles.
function spline(points: number[], t: number, stride = 1) {
  const i = Math.min(Math.floor(t), Math.ceil(points.length / stride) - 2);
  const u = t - i;
  const a = points[i * stride],
    b = points[(i + 1) * stride];
  const from = (b - (points[(i - 1) * stride] ?? a)) / 2;
  const to = ((points[(i + 2) * stride] ?? b) - a) / 2;
  return a + (b - a) * u * u * (3 - 2 * u) + u * (1 - u) * ((1 - u) * from - u * to);
}

function height(row: number[], x: number) {
  let i = 0;
  while (i + 4 < row.length && row[i + 2] < x) i += 2;
  const u = (x - row[i]) / (row[i + 2] - row[i]);
  return spline(row.slice(1), i / 2 + u, 2);
}

function makeMesh(left: number, lines: number) {
  const columns: number[][] = [];
  for (let x = left; x <= 1440; x += 5) {
    columns.push(RIDGES.map((row) => height(row, x)));
  }
  const mesh = Array.from({ length: lines + 1 }, (_, i) => {
    const t = i / lines;
    return Float32Array.from(columns, (column) => spline(column, t * (RIDGES.length - 1)));
  });
  // Don't ink contours hidden behind a closer peak.
  const horizon = new Float32Array(columns.length).fill(Infinity);
  for (let i = lines; i >= 0; i--) {
    const row = mesh[i];
    for (let j = 0; j < row.length; j++) {
      if (row[j] > horizon[j] + 9) row[j] = NaN;
      else horizon[j] = Math.min(row[j], horizon[j]);
    }
  }
  return mesh;
}

// Bake the stippled, right-facing slopes once per size. Only the contour
// lines and the particles need projection on each animation frame.
function shade(mesh: Float32Array[], left: number, color: string) {
  const texture = document.createElement('canvas');
  texture.width = 1440 - left;
  texture.height = 760;
  const ink = texture.getContext('2d', { willReadFrequently: true });
  if (!ink) return texture;
  ink.fillStyle = color;
  let seed = 715;
  for (let i = 0; i < mesh.length - 1; i++) {
    const row = mesh[i];
    for (let j = 1; j < row.length; j++) {
      const x = left + j * 5;
      const depth = mesh[i + 1][j] - row[j];
      const slope = (row[j] - row[j - 1]) / 5;
      if (!Number.isFinite(depth + slope)) continue;
      const basin = (cx: number, cy: number, w: number, h: number) =>
        Math.exp(-(((x - cx) / w) ** 2 + ((row[j] - cy) / h) ** 2));
      const shadow =
        basin(1282, 188, 69, 46) +
        basin(1014, 332, 105, 49) +
        basin(790, 438, 80, 29) +
        basin(1034, 496, 76, 54) +
        basin(1309, 442, 110, 50) +
        basin(776, 550, 119, 47) +
        basin(856, 577, 61, 48);
      const light =
        Math.min(1, Math.max(0, 0.23 * slope + shadow * 0.75)) *
        Math.min(1, Math.max(0, (655 - row[j]) / 90));
      if (light < 0.025 || depth < 0) continue;
      const points = Math.round(Math.min(42, depth * 3.6 * light));
      for (let k = 0; k < points; k++) {
        seed = (1664525 * seed + 1013904223) >>> 0;
        const dx = ((seed & 65535) * 5) / 65536;
        const dy = ((seed >>> 16) * depth) / 65536;
        ink.setTransform(1, slope, 0, 1, x - left - dx, row[j] + dy - slope * dx);
        ink.fillRect(-1, 0, 2.0, 0.86);
      }
    }
  }
  return texture;
}

export function HeroSimulation() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const colors = useContext(PlotPalette);
  const elapsed = useRef(0);

  useEffect(() => {
    const element = canvas.current!;
    // CPU rasterization avoids GPU stalls on the many fine dashed paths.
    const ctx = element.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let left = 0,
      viewHeight = 760,
      scale = 1,
      time = elapsed.current;
    let frame = 0,
      last = 0,
      visible = false;
    let mesh: Float32Array[] = [];
    let shadow: HTMLCanvasElement;
    const pointer = { x: 0, y: 0, strength: 0, active: false };
    const paths = TRAILS.map((trail) => ({
      xs: trail.filter((_, i) => i % 2 === 0),
      ys: trail.filter((_, i) => i % 2 === 1),
    }));

    function paint() {
      const c = ctx!;
      c.clearRect(left, 0, 1440 - left, viewHeight);
      const px = pointer.x,
        py = pointer.y,
        force = pointer.strength;
      const motion = Math.sin(time * 0.8);
      c.drawImage(shadow, left, motion * 3);
      c.lineWidth = Math.max(1, 0.58 / scale);
      c.lineJoin = 'round';
      c.strokeStyle = colors.cover;
      const n = mesh.length - 1;
      mesh.forEach((row, i) => {
        const t = i / n;
        const drift = 2 * Math.sin(time * 0.5 + t * 11);
        const fade = Math.max(0, (t - 0.63) / 0.37);
        c.globalAlpha = 0.94 - 0.55 * fade;
        c.setLineDash(i % 6 === 2 ? [1.5, 1.7] : fade ? [29 * (1 - fade) ** 2 + 1, 5 * fade] : []);
        c.beginPath();
        for (let j = 0; j < row.length; j++) {
          if (Number.isNaN(row[j])) continue;
          const x = left + 5 * j + (j === row.length - 1 ? 6 : j === 0 ? -6 : 0);
          let y = row[j] + motion * 3 + Math.sin(0.018 * x + row[j] * 0.012 + time * 0.7) * 5;
          if (force > 0.005) {
            const dx = x - px,
              dy = y - py;
            y -= force * 38 * Math.exp(-(dx * dx + dy * dy) / 15000);
          }
          if (j === 0 || Number.isNaN(row[j - 1])) c.moveTo(x + drift, y);
          else c.lineTo(x + drift, y);
        }
        c.stroke();
      });

      c.setLineDash([]);
      for (let i = 1; i < 14; i++) {
        const radius = i * 10;
        c.globalAlpha = 0.68 * (1 - i / 14);
        c.beginPath();
        c.ellipse(856 - i * 2, 612 + motion * 4 + i * 2, radius, 0.37 * radius, -0.025, 0, 2 * Math.PI);
        c.stroke();
      }
      c.fillStyle = '#ff7800';
      const dot = (x: number, y: number, radius: number) => {
        x += 2 * Math.sin(time * 0.5 + (y / 760) * 11);
        y += motion * 3 + Math.sin(0.018 * x + (y / 760) * 9 + time * 0.7) * 5;
        if (force > 0.005) {
          const dx = x - px,
            dy = y - py;
          const influence = force * Math.exp(-(dx * dx + dy * dy) / 15000);
          x += dx * 0.7 * influence;
          y += (dy * 0.7 - 38) * influence;
        }
        c.beginPath();
        c.arc(x, y, radius, 0, 2 * Math.PI);
        c.fill();
      };
      paths.forEach(({ xs, ys }, k) => {
        const count = k ? 16 : 37;
        const steps = xs.length - 1;
        for (let i = 0; i < count; i++) {
          const u = ((i + time * 2.6) % count) / count;
          c.globalAlpha = Math.min(1, u * 14, (1 - u) * 12);
          dot(spline(xs, u * steps), spline(ys, u * steps), 3 + Math.sin(5 * u + time) * 0.3);
        }
      });
      c.globalAlpha = 1;
      dot(856, 596, 8 + 0.7 * Math.sin(time * 3));
    }

    function animate(now: number) {
      frame = 0;
      if (!visible || document.hidden || !mesh.length) return;
      if (now - last >= 1000 / 30 - 1 || reducedMotion.matches) {
        const dt = Math.min((now - last) / 1000, 0.06);
        if (!reducedMotion.matches) time += dt;
        const target = pointer.active ? 1 : 0;
        pointer.strength +=
          (target - pointer.strength) * (reducedMotion.matches ? 1 : 1 - Math.exp(-dt * 8));
        last = now;
        paint();
      }
      if (!reducedMotion.matches) frame = requestAnimationFrame(animate);
    }

    function wake() {
      if (!frame) frame = requestAnimationFrame(animate);
    }

    const resize = new ResizeObserver(([entry]) => {
      const { width: w, height: h } = entry.contentRect;
      if (!w || !h) return;
      const compact = w / h < 1.5;
      const previousLeft = left;
      left = compact ? 640 : 0;
      viewHeight = compact ? 690 : 760;
      scale = w / (1440 - left);
      const dpr = Math.min(window.devicePixelRatio, 2);
      element.width = Math.round(w * dpr);
      element.height = Math.round(h * dpr);
      ctx.setTransform(
        element.width / (1440 - left),
        0,
        0,
        element.height / viewHeight,
        (-left * element.width) / (1440 - left),
        0,
      );
      const lines = Math.round(Math.min(109, Math.max(64, scale * 115)));
      if (previousLeft !== left || mesh.length !== lines + 1) {
        mesh = makeMesh(left, lines);
        shadow = shade(mesh, left, colors.stipple);
      }
      wake();
    });
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) wake();
    });

    const move = (event: PointerEvent) => {
      if (event.type === 'pointerdown') pointer.strength = 1;
      const rect = element.getBoundingClientRect();
      pointer.x = left + ((event.clientX - rect.left) * (1440 - left)) / rect.width;
      pointer.y = ((event.clientY - rect.top) * viewHeight) / rect.height;
      pointer.active = true;
      wake();
    };
    const leave = () => {
      pointer.active = false;
      wake();
    };
    resize.observe(element);
    observer.observe(element);
    element.addEventListener('pointermove', move);
    element.addEventListener('pointerdown', move);
    element.addEventListener('pointerleave', leave);
    element.addEventListener('pointercancel', leave);
    reducedMotion.addEventListener('change', wake);
    document.addEventListener('visibilitychange', wake);
    return () => {
      elapsed.current = time;
      resize.disconnect();
      observer.disconnect();
      cancelAnimationFrame(frame);
      element.removeEventListener('pointermove', move);
      element.removeEventListener('pointerdown', move);
      element.removeEventListener('pointerleave', leave);
      element.removeEventListener('pointercancel', leave);
      reducedMotion.removeEventListener('change', wake);
      document.removeEventListener('visibilitychange', wake);
    };
  }, [colors]);

  return (
    <canvas
      ref={canvas}
      aria-hidden="true"
      style={{
        display: 'block',
        width: '100%',
        height: '100%',
        maskImage: 'linear-gradient(to top, transparent, black 10%)',
      }}
    />
  );
}
