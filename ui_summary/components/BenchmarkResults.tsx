// SPDX-License-Identifier: Apache-2.0
import { useState } from 'react';
import {
  EMPIRICAL_RESULTS_D50, SOCO11_RESULTS_D500, ANOVA_SIGNIFICANCE_DATA,
  WILCOXON_WINS_DATA, REAL_WORLD_PROBLEMS, BENCHMARK_FUNCTIONS,
} from '../data/sdaoData';
import './results.css';

const categories = ['Scalability', 'SOCO11', 'Statistics', 'Applications', 'Functions'];
const columns = ['Standard', 'Stochastic', 'Real-world', 'CEC 2017'];
const dimensions = ['d10', 'd25', 'd50', 'd100'] as const;

interface TableProps {
  title: string;
  headings: string[];
  rows: string[][];
  focus?: number;
}
function Table({ title, headings, rows, focus }: TableProps) {
  return <div className="data-table" tabIndex={0} role="region" aria-label={title}>
    <table>
      <caption>{title}</caption>
      <thead><tr>{headings.map((heading, i) =>
        <th key={heading} scope="col" data-focus={i === focus}>{heading}</th>)}</tr></thead>
      <tbody>
        {rows.map(([label, ...values]) => <tr key={label} data-sdao={label.startsWith('SDAO') || values[0] === 'SDAO'}>
          <th scope="row">{label}</th>
          {values.map((value, i) => <td key={i} data-focus={i + 1 === focus}>{value}</td>)}
        </tr>)}
      </tbody>
    </table>
  </div>;
}

export function BenchmarkResults() {
  const [view, setView] = useState(categories[0]);
  const [focus, setFocus] = useState(2);
  const stats = (row: typeof ANOVA_SIGNIFICANCE_DATA[number] | typeof WILCOXON_WINS_DATA[number]) =>
    [row.standard, row.stochastic, row.realWorld, row.cec];
  return <div className="paper-results">
    <div className="results-heading">
      <h2 className="section-title">Results</h2>
      <div className="views" role="group" aria-label="Results view">
        {categories.map(category => <button key={category} onClick={() => setView(category)}
          aria-pressed={category === view}>{category}</button>)}
      </div>
    </div>
    {view === 'Scalability' && <>
      <div className="results-info">
        <p>Mean absolute error ± standard deviation over 30 runs. Select a dimension to highlight its column.</p>
        <div className="views" role="group" aria-label="Dimension">
          {dimensions.map((key, i) => <button key={key} aria-pressed={focus === i}
            onClick={() => setFocus(i)}>d = {key.slice(1)}</button>)}
        </div>
      </div>
      <Table title="Selected comparisons · Tables 6–9" focus={focus + 1}
        headings={['Algorithm', ...columns.map((label, i) => label + ' · ' + dimensions[i].slice(1))]}
        rows={EMPIRICAL_RESULTS_D50.map(row => [row.algorithm.replace('StochasticFractalSearch', 'Stochastic Fractal Search'), ...dimensions.map(d => row[d] ?? 'N/A')])} />
    </>}
    {view === 'SOCO11' && <Table title="SOCO11 · 500 dimensions · Table 15"
      headings={['Function', 'Best algorithm', 'Mean ± SD']}
      rows={SOCO11_RESULTS_D500.map(row => [row.function, row.bestAlgo, row.bestValue])} />}
    {view === 'Statistics' && <>
      <Table title="One-way ANOVA p-values · Table 10" headings={['Dimension', ...columns]}
        rows={ANOVA_SIGNIFICANCE_DATA.map(row => [row.dim, ...stats(row)])} />
      <Table title="Wilcoxon rank-sum wins for SDAO at d = 50 · Table 12" headings={['Compared with', ...columns]}
        rows={WILCOXON_WINS_DATA.map(row => [row.algorithm, ...stats(row)])} />
    </>}
    {view === 'Applications' && REAL_WORLD_PROBLEMS.map(row =>
      <article key={row.title}><div><h3>{row.title}</h3><span>{row.application}</span></div>
        <p>{row.objective}</p><small>{row.reference}</small></article>)}
    {view === 'Functions' && BENCHMARK_FUNCTIONS.map(row =>
      <article key={row.id}><div><h3>{row.name}</h3><span>{row.searchSpace}</span></div>
        <p>{row.characteristics}</p><small>{row.modality}</small>
        {row.equationDisplay && <details><summary>Equation in LaTeX</summary><code>{row.equationDisplay}</code></details>}
      </article>)}
  </div>;
}
