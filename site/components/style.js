/** Styles shared by the dashboards. */
export const CSS = `
.arlu {
  --arlu-y: #257de0; --arlu-u: #f2a600; --arlu-R: #00b894;
  --arlu-c: #008a17; --arlu-zneg: #f47230; --arlu-w: #6a4ce2; --arlu-d: #ee7fac;
  --arlu-v: var(--site-gray-900);
  --arlu-loom: #0088a3; --arlu-bar: #a86d0c; --arlu-dot: #c43d6b; --arlu-noise: #7360d6;
  --arlu-ink: var(--site-gray-500);
  --arlu-body: color-mix(in srgb, var(--site-gray-900) 5%, var(--site-chrome-bg));
  margin-top: 1.25rem; font-variant-numeric: tabular-nums;
}
.dark .arlu {
  --arlu-y: #338ced; --arlu-u: #d28e05; --arlu-R: #00a888;
  --arlu-c: #0aac23; --arlu-zneg: #e76624; --arlu-w: #9887ef; --arlu-d: #e24d8b;
  --arlu-loom: #1d9aa6; --arlu-bar: #c08420; --arlu-dot: #d9507e; --arlu-noise: #8f7ae8;
}
.arlu button {
  padding: .3rem .65rem; border: 1px solid var(--site-gray-200); border-radius: .35rem;
  color: var(--site-gray-900); font-size: .8125rem;
}
.arlu button:hover { background: var(--site-gray-100); }
.arlu .arlu-icon { display: inline-grid; place-items: center; width: 2rem; height: 2rem;
  padding: 0; }
.arlu-icon svg { width: 1rem; height: 1rem; }
.arlu input[type="range"] { accent-color: var(--site-primary-600); min-width: 0; }
.arlu :is(select, input[type="number"]) {
  width: 100%; padding: .2rem .35rem; border: 1px solid var(--site-gray-200);
  border-radius: .3rem; background: transparent; color: var(--site-gray-900); font: inherit;
}
.arlu select option { background: var(--site-chrome-bg); }
.arlu-group {
  margin: 0; padding: .5rem .75rem .65rem; border: 1px solid var(--site-gray-200);
  border-radius: .5rem;
}
.arlu-group legend { padding-inline: .25rem; color: var(--site-gray-900);
  font-size: .8125rem; font-weight: 600; }
.arlu-slider {
  display: grid; grid-template-columns: 8.5rem minmax(0, 1fr) 3.2rem; align-items: center;
  column-gap: .5rem; margin-top: .3rem; font-size: .75rem; color: var(--site-gray-600);
}
.arlu-slider span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.arlu-slider b, .arlu-slider output { color: var(--site-gray-900); }
.arlu-slider output { text-align: end; }
.arlu-protocol { font-size: .8125rem; overflow-x: auto; }
.arlu-protocol table { width: 100%; margin: 0; border-collapse: collapse; display: table; }
.arlu-protocol :is(th, td) { padding: .2rem .3rem; border: 0; background: none; }
.arlu-protocol th { color: var(--site-gray-500); font-weight: 500; text-align: start; }
.arlu-protocol tr { border: 0; background: none !important; }
.arlu-protocol td:first-child { min-width: 11rem; }
.arlu-protocol-foot { display: flex; align-items: center; gap: .6rem; margin-top: .35rem;
  color: var(--site-gray-500); font-size: .75rem; }
.arlu-transport {
  position: sticky; top: var(--nextra-navbar-height, 4rem); z-index: 5;
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin-top: 1.25rem; padding: .5rem 0; border-block: 1px solid var(--site-gray-200);
  background: var(--site-chrome-bg);
}
.arlu-time { min-width: 7rem; color: var(--site-gray-600); font-size: .8125rem; }
.arlu-run { color: var(--site-gray-500); font-size: .75rem; }
.arlu-speed { display: flex; align-items: center; gap: .4rem; margin-inline-start: auto;
  color: var(--site-gray-600); font-size: .8125rem; }
.arlu-speed input { width: 7rem; }
.arlu-mark { stroke: var(--site-gray-500); stroke-width: 1.25; stroke-dasharray: 1.5 3;
  stroke-linecap: round; }
.arlu-window { display: flex; align-items: center; gap: .4rem; font-size: .8125rem;
  color: var(--site-gray-600); }
.arlu-speed span { min-width: 2.5rem; }
.arlu-timeline { position: relative; flex-basis: 100%; margin: 0 .4rem; cursor: pointer;
  touch-action: none; outline-offset: 4px; user-select: none; }
.arlu-tl-labels { position: relative; height: 1.15rem; }
.arlu-tl-labels span { position: absolute; top: 0; display: flex; align-items: center;
  gap: .55rem; padding-inline-start: .15rem; overflow: hidden; color: var(--site-gray-700);
  font-size: .6875rem; font-weight: 600; white-space: nowrap; }
.arlu-tl-labels em { display: inline-flex; align-items: center; gap: .2rem; font-style: normal;
  font-weight: 400; color: var(--site-gray-500); }
.arlu-tl-labels em i { width: .5rem; height: .5rem; border-radius: 1px; }
.arlu-tl-lane { position: relative; height: 1.9rem; overflow: hidden;
  border: 1px solid var(--site-gray-300); border-radius: .35rem; background: var(--arlu-body); }
.arlu-tl-block { position: absolute; inset-block: 0; border-inline-start: 1px solid
  var(--site-gray-300); background: color-mix(in srgb, var(--site-gray-500) 10%, transparent); }
.arlu-tl-block:first-child { border-inline-start: 0; }
.arlu-tl-block[data-off] { background: repeating-linear-gradient(135deg, transparent 0 5px,
  color-mix(in srgb, var(--site-gray-500) 14%, transparent) 5px 6px); }
.arlu-tl-marks i { position: absolute; inset-block: .3rem; min-width: 2px;
  border-radius: 1px; }
.arlu-timeline i[data-p] { background: var(--site-gray-900); }
.arlu-timeline i[data-p="loom"] { background: var(--arlu-loom); }
.arlu-timeline i[data-p="bar"] { background: var(--arlu-bar); }
.arlu-timeline i[data-p="dot"] { background: var(--arlu-dot); }
.arlu-timeline i[data-p="noise"] { background: var(--arlu-noise); }
.arlu-tl-fill { position: absolute; inset-block: 0; left: 0; pointer-events: none;
  background: color-mix(in srgb, var(--site-primary-600) 16%, transparent); }
.arlu-tl-view { position: absolute; inset-block: 0; pointer-events: none;
  outline: 2px solid var(--site-primary-600); outline-offset: -2px; border-radius: 2px;
  background: color-mix(in srgb, var(--site-primary-600) 10%, transparent); }
.arlu-unzoom { font-size: .75rem; padding: .15rem .5rem; border-radius: .25rem; cursor: pointer;
  border: 1px solid var(--site-gray-400); background: none; color: inherit; }
.arlu-tl-ruler { position: relative; height: 1.25rem; cursor: col-resize;
  color: var(--site-gray-500); font-size: .6875rem; font-variant-numeric: tabular-nums; }
.arlu-tl-ruler span { position: absolute; top: 0; padding-top: .3rem; white-space: nowrap;
  transform: translateX(-50%); }
.arlu-tl-ruler span::before { content: ''; position: absolute; top: 0; left: 50%; width: 1px;
  height: .25rem; background: var(--site-gray-400); }
.arlu-tl-ruler span:first-child { transform: none; }
.arlu-tl-ruler span:first-child::before { left: 0; }
.arlu-tl-ruler span:last-child:not(:first-child) { transform: translateX(-100%); }
.arlu-tl-ruler span:last-child:not(:first-child)::before { left: auto; right: 0; }
.arlu-tl-head { position: absolute; top: .9rem; bottom: 1.1rem; width: 2px; margin-left: -1px;
  border-radius: 1px; background: var(--site-primary-600); pointer-events: none; }
.arlu-tl-head::before { content: ''; position: absolute; top: 0; left: 50%; width: 10px;
  height: 10px; border-radius: 50%; background: var(--site-primary-600);
  transform: translate(-50%, -30%); }
.arlu-main {
  display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 1.25rem;
  align-items: start; margin-top: 1rem;
}
@media (width < 760px) { .arlu-main { grid-template-columns: minmax(0, 1fr); } }
.arlu-figure { display: block; width: 100%; height: auto; }
.arlu-figure text { font-family: inherit; }
.arlu-art-outline path { fill: var(--arlu-ink); stroke: var(--arlu-ink); stroke-width: 3.2;
  stroke-linejoin: round; }
.arlu-art-fill path { fill: var(--arlu-body); }
.arlu-art-detail path { fill: none; stroke: var(--arlu-ink); stroke-width: 1.4;
  stroke-linecap: round; }
.arlu-art-weave path { fill: none; stroke: var(--arlu-ink); stroke-width: 1; opacity: .6; }
.arlu-screen > rect { fill: #050505; stroke: var(--arlu-ink); stroke-width: 1.5; }
.arlu-screen .arlu-cell { fill: #171717; }
.arlu-cell { fill: var(--site-gray-100); }
.arlu-plot { fill: color-mix(in srgb, var(--arlu-body) 72%, transparent); stroke-width: 1.5; }
.arlu-frame { fill: none; stroke: var(--arlu-ink); stroke-width: 1.25; stroke-dasharray: 4 3; }
.arlu-sub { font-size: 10px; }
.arlu-tabs { display: flex; gap: .25rem; margin-bottom: .6rem;
  border-bottom: 1px solid var(--site-gray-200); }
.arlu .arlu-tabs button { margin-bottom: -1px; border: 0; border-bottom: 2px solid transparent;
  border-radius: 0; color: var(--site-gray-500); font-weight: 600; }
.arlu .arlu-tabs button[aria-selected="true"] { border-bottom-color: var(--site-primary-600);
  color: var(--site-gray-900); }
.arlu-stack { display: flex; flex-direction: column; gap: .6rem; }
.arlu-stack > button { align-self: flex-start; }
.arlu-panel { margin: 0; padding: .5rem .65rem; border: 1px solid var(--site-gray-200);
  border-radius: .5rem; background: var(--arlu-body); }
.arlu-panel figcaption { display: flex; align-items: center; gap: .4rem; margin-bottom: .4rem;
  color: var(--site-gray-600); font-size: .8125rem; white-space: nowrap; overflow: hidden; }
.arlu-panel b { color: var(--site-gray-900); }
.arlu-now { margin-inline-start: auto; flex-shrink: 0; color: var(--site-gray-900);
  font-weight: 600; font-variant-numeric: tabular-nums; }
.arlu-swatch { width: .6rem; height: .6rem; border-radius: 2px; }
.arlu-panel svg { display: block; width: 100%; height: auto; }
.arlu-panel p { margin: .3rem 0 0; color: var(--site-gray-500); font-size: .7rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  font-variant-numeric: tabular-nums; }
.arlu-label { fill: var(--site-gray-600); font-size: 14px; }
.arlu-value { fill: var(--site-gray-900); font-weight: 600; font-variant-numeric: tabular-nums; }
.arlu-halo { paint-order: stroke; stroke: var(--arlu-body); stroke-width: 4px;
  stroke-linejoin: round; }
.arlu-axis { fill: var(--site-gray-500); font-size: 12px; }
.arlu-baseline { stroke: var(--site-gray-400); stroke-width: 1; }
.arlu-playhead { stroke: var(--site-gray-900); stroke-width: 1.25; opacity: .7; }
.arlu-crosshair { stroke: var(--site-gray-500); stroke-width: 1; stroke-dasharray: 3 3; }
.arlu-ring { stroke: var(--site-chrome-bg); stroke-width: 2; }
.arlu-tip { fill: var(--site-gray-900); font-size: 12px; font-weight: 600;
  paint-order: stroke; stroke: var(--arlu-body); stroke-width: 4px; }
.arlu-cards {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(14rem, 1fr));
  gap: .75rem; margin-top: 1.5rem;
}
.arlu-card {
  display: flex; flex-direction: column; gap: .4rem; padding: .75rem .85rem;
  border: 1px solid var(--site-gray-200); border-radius: .5rem; font-size: .8125rem;
  color: var(--site-gray-600);
}
.arlu-card[data-active="true"] { border-color: var(--site-primary-600);
  background: var(--site-primary-100); }
.arlu-card h4 { margin: 0; color: var(--site-gray-900); font-size: .9rem; font-weight: 650; }
.arlu-card p, .arlu-card ul { margin: 0; }
.arlu-card ul { padding-inline-start: 1rem; list-style: disc; }
.arlu-card .arlu-result { flex: 1; color: var(--site-gray-900); }
.arlu-wide { grid-column: 1 / -1; }
.arlu-card.arlu-wide ul { columns: 2 18rem; column-gap: 2rem; }
.arlu-cards > h3 { margin: .75rem 0 0; font-size: 1.125rem; font-weight: 650; }
.arlu-card button { align-self: flex-start; }
.arlu-note { margin: .6rem 0 0; color: var(--site-gray-600); font-size: .8125rem; }
.arlu-row { display: flex; flex-wrap: wrap; gap: .5rem; }
.arlu-node { cursor: pointer; }
.arlu-node circle { stroke: var(--arlu-ink); stroke-width: 1.5; }
.arlu-node[data-picked="true"] circle { stroke: var(--site-gray-900); stroke-width: 3; }
.arlu-node text { font-size: 11px; font-weight: 600; fill: var(--site-gray-900); text-anchor: middle;
  paint-order: stroke; stroke: var(--arlu-body); stroke-width: 3px; pointer-events: none; }
.arlu-member { cursor: pointer; }
.arlu-member > rect:first-child { fill: transparent; }
.arlu-member[data-picked="true"] > rect:first-child { stroke: var(--site-gray-900);
  stroke-width: 1.5; }
`
