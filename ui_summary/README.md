# SDAO — Visual Summary

Interactive web companion to the paper
**"Stochastic diffusion adaptive optimization, a novel metaheuristic approach"**
by Ricardo M. Leal Lopez, published in *Discover Analytics* (2026) 4:6.

Live site: <https://sdao.papers.ricardoleal20.dev>

## Stack

- React 19 + TypeScript
- Vite 6 (build-time Tailwind CSS v4, self-hosted fonts)
- Canvas for the interactive landscape and particles, SVG for convergence and the method walkthrough

## Develop

```bash
npm ci
npm run dev      # http://localhost:3000
```

## Explore the demo

- Start a run from the cover, or open `#simulator` for the Rastrigin example.
- Drag to rotate, pinch to zoom or use the wheel after focusing the plot.
  The arrow keys rotate, + and − zoom, and Home resets the camera.
- Pause, step or scrub through the 300 iterations. Replay reuses the recorded
  positions. New run changes the seed in the settings dialog.
- The four method diagrams use iteration 108 of the default run. Exact
  trajectories can vary across JavaScript engines due to floating-point math.

The cover is an illustration. The interactive two-dimensional model uses the
browser demo's simplified update rules, normalized scores and optional
observation noise. Swarm attraction and gradient descent are illustrative
baselines. The paper's benchmark tables use separate data in `data/sdaoData.ts`.
The Python and Rust research code is independent of this UI.

## Build

```bash
npm test         # Node 22.6+
npm run typecheck
npm run build    # outputs dist/
npm run preview  # serve the production build locally
```

## Deploy

Deploys automatically to GitHub Pages on every push to `main` that touches this
folder (see `.github/workflows/deploy-ui-summary.yml`). The custom domain is
`sdao.papers.ricardoleal20.dev`.
