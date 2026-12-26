// SPDX-License-Identifier: Apache-2.0
import { useState } from 'react';
import { ABLATION_STUDY_DATA } from '../data/sdaoData';

export function AblationStudy() {
  const [degree, setDegree] = useState(10);
  const [selected, setSelected] = useState(0);
  const sample = ABLATION_STUDY_DATA[selected];
  return <section className="ablation">
    <div>
      <h3>Stochastic benchmark</h3>
      <p>Mean error ± standard deviation at d = 50 across 30 runs (Table 13).</p>
      <div className="variants">
        {ABLATION_STUDY_DATA.map((item, i) =>
          <button key={item.variant} onClick={() => setSelected(i)} aria-pressed={selected === i}>
            <span>{item.variant}</span><span>{item.meanError} ± {item.stdDev}</span>
          </button>)}
      </div>
      <p aria-live="polite">{sample.desc}. {selected !== 0 &&
        <>Mean error was {(sample.meanError / ABLATION_STUDY_DATA[0].meanError).toFixed(2)} times the full model’s error.</>}</p>
    </div>
    <div>
      <h3>Neighborhood size</h3>
      <p>Explore the sensitivity to the number of neighbors used for the density estimate (Figure 3).</p>
      <div className="views" role="group" aria-label="Number of neighbors">
        {[5, 10, 20, 40].map(m => <button key={m} onClick={() => setDegree(m)} aria-pressed={m === degree}>m = {m}</button>)}
      </div>
      <p aria-live="polite">{degree === 5 ? 'Small neighborhoods give noisy estimates of the local center.'
        : degree === 40 ? 'Large neighborhoods can average together particles from different basins.'
          : 'The reported error is relatively stable between 10 and 20 neighbors.'}</p>
    </div>
  </section>;
}
