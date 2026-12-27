// SPDX-License-Identifier: Apache-2.0
import { createContext } from 'react';

// Canvas pixels need an explicit repaint whenever the page palette changes.
// Keep these objects stable so that simulation ticks reuse the cached mesh.
export const plotColors = {
  light: {
    cover: '#003ada', stipple: '#0735ca',
    grid: '#94a1bf', tick: '#545965', axis: '#141728',
    mesh: '#103edc', crosshatch: 'rgba(23,57,205,.32)',
    shades: Array.from({ length: 32 }, (_, i) =>
      `rgb(${253 - i * 4}, ${251 - i * 3}, ${248 - i * .4})`),
    plane: '#f4f5ff', minor: '#91a7ef', major: '#083ace',
    rim: '#fffaf5', contours: [17, 59, 216],
  },
  dark: {
    cover: '#82a6ff', stipple: '#547ff0',
    grid: '#687493', tick: '#b7bfd2', axis: '#f5f5f7',
    mesh: '#8dabff', crosshatch: 'rgba(119,152,255,.38)',
    shades: Array.from({ length: 32 }, (_, i) =>
      `rgb(${18 + i * 1.3}, ${25 + i * 2}, ${48 + i * 4})`),
    plane: '#161e36', minor: '#48649e', major: '#91b1ff',
    rim: '#101116', contours: [123, 161, 255],
  },
};

export type PlotColors = typeof plotColors.light;
export const PlotPalette = createContext<PlotColors>(plotColors.light);
