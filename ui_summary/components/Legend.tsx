// SPDX-License-Identifier: Apache-2.0
export function Legend() {
  return <div className="plot-key">
    <span><i aria-hidden="true" />Search particles</span>
    <span>
      <svg aria-hidden="true" viewBox="0 0 48 13">
        <path d="M1 7Q12 -2 24 7T47 7" stroke="var(--blue)" strokeWidth="1.75" fill="none" />
      </svg>
      Objective surface
    </span>
  </div>;
}
