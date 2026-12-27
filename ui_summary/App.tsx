// SPDX-License-Identifier: Apache-2.0
import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, BookOpen, Check, ChevronDown, Copy, Github, Menu, Moon, Play, Sun, X } from 'lucide-react';
import { PlotPalette, plotColors } from './plotColors';
import { HeroSimulation } from './components/HeroSimulation';
import { TheoreticalFoundations } from './components/TheoreticalFoundations';
import { AdaptiveMechanics } from './components/AdaptiveMechanics';
import { BenchmarkResults } from './components/BenchmarkResults';
import { AblationStudy } from './components/AblationStudy';
import { SDAOSimulator } from './components/SDAOSimulator';
import { Method } from './components/Method';
import { Legend } from './components/Legend';

const repository = 'https://github.com/ricardoleal20/SDAO';
const paper = 'https://doi.org/10.1007/s44257-025-00054-1';
const pages = ['Overview', 'Simulator', 'Method', 'Results'];
const citation = `@article{leal2026sdao,
  title={Stochastic diffusion adaptive optimization, a novel metaheuristic approach},
  author={Leal Lopez, Ricardo M.},
  journal={Discover Analytics},
  volume={4},
  pages={6},
  year={2026},
  doi={10.1007/s44257-025-00054-1}
}`;

function Navigation({ dark, onThemeChange }: { dark: boolean; onThemeChange: () => void }) {
  const themeAction = dark ? 'Switch to light mode' : 'Switch to dark mode';
  const [active, setActive] = useState('Overview');
  const [menu, setMenu] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  const header = useRef<HTMLElement>(null);

  useEffect(() => {
    function track() {
      const current = pages.filter(name => {
        const section = document.getElementById(name.toLowerCase());
        return section && section.getBoundingClientRect().top <= Math.min(200, window.innerHeight * .27);
      });
      setActive(current.at(-1) ?? 'Overview');
    }
    function dismiss(e: Event) {
      if (!header.current?.contains(e.target as Node)) setMenu(false);
    }
    function escape(e: KeyboardEvent) {
      if (e.key === 'Escape' && header.current?.contains(document.activeElement)) {
        setMenu(false);
        toggle.current?.focus();
      }
    }
    track();
    window.addEventListener('scroll', track, { passive: true });
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('focusin', dismiss);
    document.addEventListener('keydown', escape);
    return () => {
      window.removeEventListener('scroll', track);
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('focusin', dismiss);
      document.removeEventListener('keydown', escape);
    };
  }, []);

  return <header className="masthead" ref={header}>
    <div className="wrap">
      <a href="#overview" className="brand" onClick={() => setMenu(false)}>
        <img src="./ridge.svg" width="100" height="42" alt="" />SDAO
      </a>
      <div className="utilities">
        <a href={repository} aria-label="GitHub" className="source" target="_blank" rel="noreferrer"><Github /></a>
        <a href={paper} className="read" target="_blank" rel="noreferrer" aria-label="Read paper"><BookOpen /><span>Read paper</span></a>
        <button type="button" className="theme-toggle" title={themeAction} aria-label={themeAction} onClick={onThemeChange}>
          {dark ? <Sun aria-hidden="true" /> : <Moon aria-hidden="true" />}
        </button>
        <button className="menu-toggle" aria-label={menu ? 'Close menu' : 'Open menu'} ref={toggle} aria-expanded={menu}
          aria-controls="navigation" onClick={() => setMenu(!menu)}>{menu ? <X /> : <Menu />}</button>
      </div>
      <nav id="navigation" aria-label="Main" data-open={menu} onClick={() => setMenu(false)}>
        {pages.map(name => <a key={name} href={'#' + name.toLowerCase()} aria-current={active === name ? 'location' : undefined}>{name}</a>)}
        <a href="#author" className="compact-only">Author &amp; citation</a>
        <a href={repository} className="compact-only" target="_blank" rel="noreferrer">GitHub <ArrowUpRight /></a>
      </nav>
    </div>
  </header>;
}

function Attribution() {
  const [status, setStatus] = useState<'ready' | 'copied' | 'manual'>('ready');
  useEffect(() => {
    if (status !== 'copied') return;
    const timer = window.setTimeout(() => setStatus('ready'), 2500);
    return () => window.clearTimeout(timer);
  }, [status]);
  async function copy() {
    try {
      await navigator.clipboard.writeText(citation);
      setStatus('copied');
    } catch {
      setStatus('manual');
    }
  }
  return <footer className="wrap attribution" id="author">
    <div>
      <h2 className="caption">Author &amp; citation</h2>
      <a className="author-link" href="https://portfolio.ricardoleal20.dev">Ricardo M. Leal Lopez <ArrowUpRight /></a>
      <p>Discover Analytics, volume 4, article 6 (2026)</p>
    </div>
    <div className="sources">
      <a href={paper}><BookOpen /> Read paper</a>
      <a href={repository}><Github /> GitHub</a>
      <button className="link" onClick={copy}>
        {status === 'copied' ? <Check /> : <Copy />}
        <span aria-live="polite">{status === 'copied' ? 'Copied' : 'Copy BibTeX'}</span>
      </button>
    </div>
    {status === 'manual' && <textarea readOnly rows={9} aria-label="Copy BibTeX manually" value={citation} onFocus={e => e.target.select()} />}
    <small>© 2026 Ricardo M. Leal Lopez · Article licensed under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></small>
  </footer>;
}

export default function App() {
  const [request, setRequest] = useState(0);
  const [dark, setDark] = useState(() => document.documentElement.dataset.theme === 'dark');
  function toggleTheme() {
    const theme = dark ? 'light' : 'dark';
    const root = document.documentElement;
    root.dataset.theme = theme;
    document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')!.content =
      getComputedStyle(root).getPropertyValue('--paper').trim();
    setDark(!dark);
    try {
      localStorage.setItem('rl-theme', theme);
    } catch { /* Keep the selection for this visit if storage is unavailable. */ }
  }

  useEffect(() => {
    // Preserve links from the portfolio and from the previous paper site.
    function openSection() {
      const id = location.hash.slice(1);
      const section = document.getElementById(id === 'hero-sim' ? 'simulator' : id);
      if (section instanceof HTMLDetailsElement) section.open = true;
      section?.scrollIntoView({ behavior: 'instant' });
    }
    if (location.hash) openSection();
    window.addEventListener('hashchange', openSection);
    return () => window.removeEventListener('hashchange', openSection);
  }, []);

  return <PlotPalette.Provider value={dark ? plotColors.dark : plotColors.light}>
    <Navigation dark={dark} onThemeChange={toggleTheme} />
    <main>
      <section id="overview" className="cover">
        <div className="cover-art"><HeroSimulation /></div>
        <div className="wrap cover-copy">
          <div className="caption">Discover Analytics <span>/</span> 2026</div>
          <h1>Stochastic <br className="compact-only" />Diffusion <br className="wide-only" />Adaptive <em>Optimization</em></h1>
          <a href="#author" className="byline">Ricardo M. Leal Lopez</a>
          <p>When particles crowd around one solution, diffusion pushes them toward unexplored regions.</p>
          <div className="cover-actions">
            <a href="#simulator" className="primary" onClick={() => setRequest(n => n + 1)}>
              <Play fill="currentColor" />Run simulation
            </a>
            <a href="#method" className="link">View method</a>
          </div>
        </div>
        <Legend />
      </section>
      <SDAOSimulator request={request} />
      <Method />
      <div className="wrap readings">
        <details id="theory"><summary>Theory and equations <ChevronDown /></summary><TheoreticalFoundations /></details>
        <details id="mechanics"><summary>Adaptive mechanisms <ChevronDown /></summary><AdaptiveMechanics /></details>
      </div>
      <section id="results" className="wrap">
        <BenchmarkResults />
        <div className="readings">
          <details id="ablation"><summary>Ablation study and sensitivity <ChevronDown /></summary><AblationStudy /></details>
        </div>
      </section>
    </main>
    <Attribution />
  </PlotPalette.Provider>;
}
