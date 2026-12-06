// Main browser entry point: simulation loop, rendering and viewer controls.

import { createRenderer } from './renderer.js';
import { downloadJSON, readTextFile, saveSavedModels } from './store.js';
import { Level } from './world.js';
import { PolicyNet } from './agents.js';
import {
  compareModels,
  hideOverlay,
  modelEntry,
  populateLevelSelect,
  populateModelSelect,
  restartCurrentView,
  selectedLevel,
  selectedLevelName,
  setHeaderStatus,
  setRunPauseLabel,
  showOverlay,
  startModel,
  state,
  toast,
  updateHud,
  updateModelInfo,
  updateViewBadge,
} from './shared.js';

const canvas = document.getElementById('view');
const render = createRenderer(canvas);
const STEP_MS = 1000 / 60;
const COMPARE_HINT =
  'Run a headless comparison to see how every model scores on the selected level.';

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

function isTypingTarget(target) {
  return (
    target instanceof HTMLElement &&
    (target.tagName === 'INPUT' ||
      target.tagName === 'SELECT' ||
      target.tagName === 'TEXTAREA' ||
      target.isContentEditable)
  );
}

window.addEventListener('keydown', (event) => {
  if (isTypingTarget(event.target)) return;
  if (event.code !== 'KeyR' || event.repeat) return;
  event.preventDefault();
  restartCurrentView();
});

window.addEventListener('blur', () => {
  lastTime = performance.now();
  accumulator = 0;
});

document.addEventListener('visibilitychange', () => {
  lastTime = performance.now();
  accumulator = 0;
});

// ---------------------------------------------------------------------------
// Simulation loop
// ---------------------------------------------------------------------------

function setRunResult(text) {
  const target = document.getElementById('run-result');
  if (!target) return;
  target.textContent = text;
  target.classList.remove('muted');
}

function runSummary(view) {
  const simulation = view.sim;
  const gates = simulation.level.checkpoints.length;
  return `${simulation.score}/${gates} gates · ${simulation.steps} steps · reward ${view.totalReward.toFixed(3)}`;
}

function finishRun(view, result) {
  view.running = false;
  view.ended = true;

  const crashed = Boolean(result?.terminated);
  const title = crashed ? 'Crashed' : 'Run complete';
  const summary = runSummary(view);

  showOverlay(title, `${summary}. Press R or click restart to run again.`);
  setHeaderStatus(title);
  setRunResult(`${title} — ${summary}.`);
  setRunPauseLabel('Run again');
}

function tick() {
  const view = state.view;
  if (!view || !view.running) return;

  const result = view.sim.step(view.agent.act(view.sim));
  view.totalReward += result.reward;

  if (result.terminated || result.truncated) finishRun(view, result);
}

let lastTime = performance.now();
let accumulator = 0;
let lastHudUpdate = 0;

function frame(now) {
  requestAnimationFrame(frame);

  const delta = Math.min(now - lastTime, 200);
  lastTime = now;
  accumulator += delta;

  let steps = 0;
  while (accumulator >= STEP_MS && steps < 5) {
    tick();
    accumulator -= STEP_MS;
    steps += 1;
  }
  if (steps === 5) accumulator = 0;

  const simulation = state.view?.sim || null;
  render({
    level: simulation?.level || selectedLevel(),
    sim: simulation,
    camera: state.camera,
    showRays: state.showRays,
  });

  if (now - lastHudUpdate > 120) {
    lastHudUpdate = now;
    updateHud();
    updateViewBadge();
    if (state.view?.running) {
      setRunResult(`Running ${state.view.label} — ${runSummary(state.view)}`);
    }
  }
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

const tabs = Array.from(document.querySelectorAll('.tab'));

function activateTab(name) {
  state.activeTab = name;
  for (const tab of tabs) {
    const active = tab.dataset.tab === name;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
  }
  for (const panel of document.querySelectorAll('.tab-panel')) {
    panel.classList.toggle('active', panel.id === `panel-${name}`);
  }
}

for (const tab of tabs) {
  tab.addEventListener('click', () => activateTab(tab.dataset.tab));
}

// ---------------------------------------------------------------------------
// Run controls
// ---------------------------------------------------------------------------

const levelSelect = document.getElementById('level-select');
const cameraSelect = document.getElementById('camera-select');
const raysToggle = document.getElementById('rays-toggle');
const modelSelect = document.getElementById('model-select');

function startSelectedModel() {
  const view = startModel(state.modelId);
  if (view) setRunResult(`Running ${view.label} — ${runSummary(view)}`);
  return view;
}

function clearCompare(message = COMPARE_HINT) {
  const output = document.getElementById('compare-output');
  if (!output) return;
  output.replaceChildren();
  output.textContent = message;
  output.classList.add('muted');
}

levelSelect.addEventListener('change', () => {
  state.levelId = levelSelect.value;
  updateModelInfo();
  clearCompare();
  const view = startModel(state.modelId, { announce: false });
  if (view) {
    setRunResult(`Running ${view.label} — ${runSummary(view)}`);
    setHeaderStatus(`Running ${view.label} on ${selectedLevelName()}`);
  }
});

modelSelect.addEventListener('change', () => {
  state.modelId = modelSelect.value;
  updateModelInfo();
  clearCompare();
  const view = startModel(state.modelId, { announce: false });
  if (view) {
    setRunResult(`Running ${view.label} — ${runSummary(view)}`);
    setHeaderStatus(`Running ${view.label} on ${selectedLevelName()}`);
  }
});

cameraSelect.addEventListener('change', () => {
  state.camera = cameraSelect.value;
});

raysToggle.addEventListener('change', () => {
  state.showRays = raysToggle.checked;
});

function restartRun() {
  restartCurrentView();
  hideOverlay();
  const view = state.view;
  if (!view) return;
  setRunResult(`Running ${view.label} — ${runSummary(view)}`);
  setHeaderStatus(`Running ${view.label} on ${selectedLevelName()}`);
}

document.getElementById('reset-button').addEventListener('click', restartRun);
document.getElementById('overlay-restart').addEventListener('click', restartRun);
document.getElementById('run-start').addEventListener('click', startSelectedModel);

document.getElementById('run-pause').addEventListener('click', (event) => {
  const view = state.view;
  if (!view) return;

  if (view.ended) {
    restartRun();
    return;
  }

  view.running = !view.running;
  event.currentTarget.textContent = view.running ? 'Pause' : 'Resume';
  if (view.running) {
    setHeaderStatus(`Running ${view.label} on ${selectedLevelName()}`);
    setRunResult(`Running ${view.label} — ${runSummary(view)}`);
  } else {
    setHeaderStatus(`Paused — ${view.label}`);
    setRunResult(`Paused — ${view.label} · ${runSummary(view)}`);
  }
});

// ---------------------------------------------------------------------------
// Model import / export
// ---------------------------------------------------------------------------

function sanitiseName(name) {
  return String(name || 'model')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'model';
}

function selectedModelPayload() {
  const entry = modelEntry();
  if (!entry?.model) return null;
  const name =
    entry.kind === 'demo'
      ? `demo-level-${entry.levelId}`
      : entry.id === 'ga'
        ? 'ga-model'
        : entry.id === 'clone'
          ? 'imitation-model'
          : entry.kind === 'imported'
            ? entry.name
            : 'model';
  return { name, model: entry.model, meta: entry.meta || {} };
}

document.getElementById('model-export').addEventListener('click', () => {
  const payload = selectedModelPayload();
  if (!payload) {
    toast('Select a neural model to export. The pure-math driver has no model file.');
    return;
  }
  downloadJSON(`driftingagent-${sanitiseName(payload.name)}`, {
    format: 'drifting-agent-model/1',
    name: payload.name,
    meta: payload.meta,
    model: payload.model,
  });
  toast(`Exported ${payload.name}.`);
});

const modelImportInput = document.getElementById('model-import');
modelImportInput.addEventListener('change', async () => {
  const file = modelImportInput.files?.[0];
  modelImportInput.value = '';
  if (!file) return;
  try {
    const data = JSON.parse(await readTextFile(file));
    const modelData = data && data.model ? data.model : data;
    PolicyNet.fromJSON(modelData);
    const name = data?.name || file.name.replace(/\.json$/i, '');
    const id = `imported:${state.saved.imported.length}`;
    state.saved.imported.push({
      name,
      model: modelData,
      meta: data?.meta || {},
    });
    if (!saveSavedModels(state.saved)) {
      toast('Model imported, but localStorage could not save it.');
    }
    state.modelId = id;
    populateModelSelect();
    clearCompare();
    const view = startModel(id, { announce: false });
    if (view) {
      setRunResult(`Running ${view.label} — ${runSummary(view)}`);
      setHeaderStatus(`Running ${view.label} on ${selectedLevelName()}`);
    }
    toast(`Imported model “${name}”.`);
  } catch (error) {
    toast(`Could not import model: ${error.message}`);
  }
});

// ---------------------------------------------------------------------------
// Level upload
// ---------------------------------------------------------------------------

const levelUploadInput = document.getElementById('level-upload');
levelUploadInput.addEventListener('change', async () => {
  const file = levelUploadInput.files?.[0];
  levelUploadInput.value = '';
  if (!file) return;
  try {
    const data = JSON.parse(await readTextFile(file));
    if (!Array.isArray(data.walls) || data.walls.length === 0) {
      throw new Error('the level has no walls');
    }
    if (!Array.isArray(data.checkpoints) || data.checkpoints.length === 0) {
      throw new Error('the level has no checkpoints');
    }
    const level = Level.fromData(data);
    const id = `uploaded-${Date.now().toString(36)}`;
    const label = data.name || file.name.replace(/\.json$/i, '') || 'Uploaded level';
    state.levels.push({ id, label, level, source: 'uploaded' });
    state.levelId = id;
    populateLevelSelect();
    updateModelInfo();
    clearCompare();
    const view = startModel(state.modelId, { announce: false });
    if (view) {
      setRunResult(`Running ${view.label} — ${runSummary(view)}`);
      setHeaderStatus(`Running ${view.label} on ${selectedLevelName()}`);
    }
    toast(
      `Loaded “${label}” — ${level.walls.length} walls, ${level.checkpoints.length} gates.`,
    );
  } catch (error) {
    toast(`Could not load level: ${error.message}`);
  }
});

// ---------------------------------------------------------------------------
// Headless comparison
// ---------------------------------------------------------------------------

function renderComparison(results) {
  const output = document.getElementById('compare-output');
  if (!output) return;
  output.replaceChildren();
  output.classList.remove('muted');

  if (!results.length) {
    output.textContent = 'No models available to compare.';
    output.classList.add('muted');
    return;
  }

  const title = document.createElement('div');
  title.className = 'compare-title';
  title.textContent = `All models on ${selectedLevelName()}`;

  const table = document.createElement('table');
  table.className = 'compare-table';

  const head = document.createElement('thead');
  const headRow = document.createElement('tr');
  for (const text of ['Model', 'Gates', 'Steps', 'Reward', 'Result']) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = text;
    headRow.append(th);
  }
  head.append(headRow);

  const body = document.createElement('tbody');
  for (const result of results) {
    const row = document.createElement('tr');
    if (result.modelId === state.modelId) row.classList.add('selected');
    const cells = [
      result.shortLabel,
      `${result.score}/${result.total}`,
      String(result.steps),
      result.reward.toFixed(2),
      result.crashed ? 'Crashed' : 'Completed',
    ];
    cells.forEach((value, index) => {
      const cell = document.createElement(index === 0 ? 'th' : 'td');
      if (index === 0) {
        cell.scope = 'row';
        cell.title = result.label;
      }
      cell.textContent = value;
      row.append(cell);
    });
    body.append(row);
  }

  table.append(head, body);
  output.append(title, table);
}

document.getElementById('compare-button').addEventListener('click', (event) => {
  const button = event.currentTarget;
  const output = document.getElementById('compare-output');
  button.disabled = true;
  if (output) {
    output.replaceChildren();
    output.textContent = 'Running every model on this level…';
    output.classList.remove('muted');
  }

  window.setTimeout(() => {
    try {
      renderComparison(compareModels());
    } catch (error) {
      if (output) {
        output.textContent = `Comparison failed: ${error.message}`;
        output.classList.add('muted');
      }
    } finally {
      button.disabled = false;
    }
  }, 40);
});

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

populateLevelSelect();
populateModelSelect();
const initialView = startModel(state.modelId, { announce: false });
if (initialView) {
  setRunResult(`Running ${initialView.label} — ${runSummary(initialView)}`);
  setHeaderStatus(`Running ${initialView.label} on ${selectedLevelName()}`);
}
updateModelInfo();
updateHud();
updateViewBadge();
setRunPauseLabel('Pause');
requestAnimationFrame(frame);
