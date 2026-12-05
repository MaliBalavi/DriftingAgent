// Main browser entry point: simulation loop, rendering, input and UI wiring.

import { createRenderer } from './renderer.js';
import { downloadJSON, readTextFile, saveSavedModels } from './store.js';
import { Level } from './world.js';
import { PolicyNet } from './agents.js';
import {
  getDemoEntry,
  hideOverlay,
  newSimulation,
  populateAgentSelect,
  populateLevelSelect,
  restartCurrentView,
  selectedLevel,
  selectedLevelName,
  setHeaderStatus,
  showOverlay,
  startAgent,
  startManual,
  state,
  toast,
  updateHeuristicTuningVisibility,
  updateHud,
  updateRecBadge,
  updateViewBadge,
} from './shared.js';
import {
  autoRecord,
  clearRecords,
  drawCloneChart,
  drawGAChart,
  pushRecord,
  startCloneTraining,
  startGATraining,
  startRecording,
  stopCloneTraining,
  stopGATraining,
  stopRecording,
  updateCloneUI,
  updateGAUI,
  updateRecordStats,
} from './training.js';

const canvas = document.getElementById('view');
const render = createRenderer(canvas);
const STEP_MS = 1000 / 60;
const GAME_KEYS = new Set([
  'KeyW',
  'KeyA',
  'KeyS',
  'KeyD',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
  'Space',
]);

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

function actionFromKeys() {
  return [
    state.keys.has('KeyW') || state.keys.has('ArrowUp'),
    state.keys.has('KeyS') || state.keys.has('ArrowDown') || state.keys.has('Space'),
    state.keys.has('KeyA') || state.keys.has('ArrowLeft'),
    state.keys.has('KeyD') || state.keys.has('ArrowRight'),
  ];
}

function restartRun() {
  restartCurrentView();
  state.keys.clear();
  hideOverlay();
  setHeaderStatus(state.view?.kind === 'manual' ? 'Manual drive' : 'Simulator ready');
}

function startDriving() {
  startManual({ recording: state.clone.recording });
  state.keys.clear();
  hideOverlay();
  setHeaderStatus(state.clone.recording ? 'Recording manual drive' : 'Manual drive');
}

window.addEventListener('keydown', (event) => {
  if (isTypingTarget(event.target)) return;
  const onButton =
    event.target instanceof HTMLElement && event.target.tagName === 'BUTTON';
  if (onButton && (event.code === 'Space' || event.code === 'Enter')) return;

  if (GAME_KEYS.has(event.code)) {
    event.preventDefault();
    state.keys.add(event.code);
    return;
  }
  if (event.code === 'KeyR' && !event.repeat) {
    event.preventDefault();
    restartRun();
  }
});

window.addEventListener('keyup', (event) => {
  state.keys.delete(event.code);
});

window.addEventListener('blur', () => {
  state.keys.clear();
});

document.addEventListener('visibilitychange', () => {
  state.keys.clear();
  lastTime = performance.now();
  accumulator = 0;
});

// ---------------------------------------------------------------------------
// Simulation loop
// ---------------------------------------------------------------------------

function finishRun(view, result) {
  view.running = false;
  view.ended = true;

  const simulation = view.sim;
  const gates = simulation.level.checkpoints.length;
  const summary = `${simulation.score}/${gates} gates · ${simulation.steps} steps · reward ${view.totalReward.toFixed(2)}`;
  const crashed = Boolean(result?.terminated);

  if (view.kind === 'preview') {
    view.sim = newSimulation();
    view.totalReward = 0;
    view.ended = false;
    view.running = true;
    return;
  }

  if (view.kind === 'manual' && state.autoRestart) {
    showOverlay(crashed ? 'Crashed' : 'Run complete', `${summary} — restarting…`);
    window.setTimeout(() => {
      if (state.view === view) startDriving();
    }, 650);
    return;
  }

  if (view.kind === 'manual' && state.clone.recording) {
    stopRecording();
    toast('Recording stopped after the crash — press Record to continue.');
  }

  const title = crashed ? 'Crashed' : 'Run complete';
  showOverlay(
    title,
    `${summary}. Press R or click restart to run again.`,
  );
  setHeaderStatus(title);

  if (view.kind === 'agent') {
    const target = document.getElementById('run-result');
    if (target) {
      target.textContent = `${crashed ? 'Crashed' : 'Completed'} — ${summary}.`;
    }
  }
}

function tick() {
  const view = state.view;
  if (!view || !view.running) return;

  let action;
  if (view.kind === 'manual') {
    action = actionFromKeys();
    if (state.clone.recording) pushRecord(view.sim.lastObservation, action);
  } else {
    action = view.agent.act(view.sim);
  }

  const result = view.sim.step(action);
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
    if (state.view?.kind === 'agent' && state.view.running) {
      const target = document.getElementById('run-result');
      if (target) {
        const view = state.view;
        const total = view.sim.level.checkpoints.length;
        target.textContent =
          `Running ${view.label} — ${view.sim.score}/${total} gates · ` +
          `${view.sim.steps} steps · reward ${view.totalReward.toFixed(2)}`;
      }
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
  if (name === 'run') populateAgentSelect();
  if (name === 'ga') {
    drawGAChart();
    updateGAUI();
  }
  if (name === 'clone') {
    drawCloneChart();
    updateRecordStats();
    updateCloneUI();
  }
}

for (const tab of tabs) {
  tab.addEventListener('click', () => activateTab(tab.dataset.tab));
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

const levelSelect = document.getElementById('level-select');
const cameraSelect = document.getElementById('camera-select');
const raysToggle = document.getElementById('rays-toggle');
const autoRestartToggle = document.getElementById('auto-restart');
const stageSelect = document.getElementById('stage-select');
const agentSelect = document.getElementById('agent-select');

levelSelect.addEventListener('change', () => {
  state.levelId = levelSelect.value;
  populateAgentSelect();
  if (state.view?.kind === 'preview' && (state.ga.running || state.clone.running)) {
    state.view.sim = newSimulation(selectedLevel());
    state.view.totalReward = 0;
    state.view.ended = false;
    state.view.running = true;
  } else {
    restartRun();
  }
  setHeaderStatus(`Level: ${selectedLevelName()}`);
});

cameraSelect.addEventListener('change', () => {
  state.camera = cameraSelect.value;
});

raysToggle.addEventListener('change', () => {
  state.showRays = raysToggle.checked;
});

autoRestartToggle.addEventListener('change', () => {
  state.autoRestart = autoRestartToggle.checked;
});

stageSelect.addEventListener('change', () => {
  state.stage = Number.parseInt(stageSelect.value, 10) || 0;
  updateHud();
  if (state.view?.kind === 'preview') {
    state.view.sim = newSimulation(selectedLevel());
    state.view.totalReward = 0;
    state.view.ended = false;
    state.view.running = true;
  } else {
    restartRun();
  }
});

agentSelect.addEventListener('change', updateHeuristicTuningVisibility);

document.getElementById('reset-button').addEventListener('click', restartRun);
document.getElementById('overlay-restart').addEventListener('click', restartRun);
document.getElementById('play-start').addEventListener('click', startDriving);

document.getElementById('run-start').addEventListener('click', () => {
  startAgent(agentSelect.value);
  const target = document.getElementById('run-result');
  if (target) target.textContent = 'Running…';
});

document.getElementById('run-pause').addEventListener('click', (event) => {
  const view = state.view;
  if (!view) return;
  if (view.ended) {
    restartRun();
    event.currentTarget.textContent = 'Pause';
    return;
  }
  view.running = !view.running;
  event.currentTarget.textContent = view.running ? 'Pause' : 'Resume';
  setHeaderStatus(view.running ? view.label || 'Running' : 'Paused');
});

// ---------------------------------------------------------------------------
// Heuristic sliders
// ---------------------------------------------------------------------------

const sliders = [
  { input: 'hm', output: 'hm-out', digits: 0 },
  { input: 'hsg', output: 'hsg-out', digits: 1 },
  { input: 'hl', output: 'hl-out', digits: 0 },
  { input: 'hww', output: 'hww-out', digits: 1 },
  { input: 'hgw', output: 'hgw-out', digits: 1 },
];

function updateSliderOutput({ input, output, digits }) {
  const element = document.getElementById(input);
  const target = document.getElementById(output);
  if (element && target) target.textContent = Number(element.value).toFixed(digits);
}

for (const slider of sliders) {
  const element = document.getElementById(slider.input);
  if (!element) continue;
  updateSliderOutput(slider);
  element.addEventListener('input', () => updateSliderOutput(slider));
  element.addEventListener('change', () => {
    if (state.view?.agentId === 'heuristic') restartRun();
  });
}

// ---------------------------------------------------------------------------
// Model import / export
// ---------------------------------------------------------------------------

function sanitiseName(name) {
  return String(name || 'model')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'model';
}

function selectedModel() {
  const id = agentSelect.value;
  if (id === 'demo') {
    const demo = getDemoEntry();
    return demo
      ? {
          name: `demo-level-${demo.levelId}`,
          model: demo.model,
          meta: demo.meta || {},
        }
      : null;
  }
  if (id === 'ga' && state.saved.ga) {
    return {
      name: 'ga-best',
      model: state.saved.ga.model,
      meta: state.saved.ga.meta || {},
    };
  }
  if (id === 'clone' && state.saved.clone) {
    return {
      name: 'behaviour-clone',
      model: state.saved.clone.model,
      meta: state.saved.clone.meta || {},
    };
  }
  if (id.startsWith('imported:')) {
    const entry = state.saved.imported[Number(id.split(':')[1])];
    return entry ? { name: entry.name, model: entry.model, meta: entry.meta || {} } : null;
  }
  return null;
}

document.getElementById('model-export').addEventListener('click', () => {
  const payload = selectedModel();
  if (!payload) {
    toast('Select a neural agent to export. The pure-math driver has no model file.');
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
    state.saved.imported.push({
      name,
      model: modelData,
      meta: data?.meta || {},
    });
    if (!saveSavedModels(state.saved)) {
      toast('Model imported, but localStorage could not save it.');
    }
    populateAgentSelect();
    agentSelect.value = `imported:${state.saved.imported.length - 1}`;
    updateHeuristicTuningVisibility();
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
    populateAgentSelect();
    restartRun();
    toast(
      `Loaded “${label}” — ${level.walls.length} walls, ${level.checkpoints.length} gates. ` +
        'It is available to GA training too.',
    );
  } catch (error) {
    toast(`Could not load level: ${error.message}`);
  }
});

// ---------------------------------------------------------------------------
// Training panels
// ---------------------------------------------------------------------------

document.getElementById('ga-start').addEventListener('click', () => {
  if (state.clone.recording) stopRecording();
  startGATraining();
});

document.getElementById('ga-stop').addEventListener('click', stopGATraining);

document.getElementById('ga-use').addEventListener('click', () => {
  if (!state.ga.bestModel) {
    toast('Run GA training first.');
    return;
  }
  const previous = state.saved.ga?.meta || {};
  state.saved.ga = {
    model: state.ga.bestModel.toJSON(),
    meta: {
      ...previous,
      fitness: state.ga.bestFitness,
      levelId: state.levelId,
      levelName: selectedLevelName(),
      date: Date.now(),
    },
  };
  saveSavedModels(state.saved);
  populateAgentSelect();
  agentSelect.value = 'ga';
  updateHeuristicTuningVisibility();
  activateTab('run');
  startAgent('ga');
  toast('Using the GA best model.');
});

document.getElementById('rec-start').addEventListener('click', startRecording);
document.getElementById('rec-stop').addEventListener('click', stopRecording);
document.getElementById('auto-record').addEventListener('click', autoRecord);
document.getElementById('clear-records').addEventListener('click', clearRecords);

document.getElementById('clone-train').addEventListener('click', () => {
  if (state.clone.recording) stopRecording();
  startCloneTraining();
});

document.getElementById('clone-stop').addEventListener('click', stopCloneTraining);

document.getElementById('clone-use').addEventListener('click', () => {
  if (!state.clone.model) {
    toast('Train a clone first.');
    return;
  }
  state.saved.clone = {
    model: state.clone.model.toJSON(),
    meta: state.clone.meta || {},
  };
  saveSavedModels(state.saved);
  populateAgentSelect();
  agentSelect.value = 'clone';
  updateHeuristicTuningVisibility();
  activateTab('run');
  startAgent('clone');
  toast('Using the behaviour-clone model.');
});

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

populateLevelSelect();
populateAgentSelect();
updateCloneUI();
updateGAUI();
updateRecordStats();
drawGAChart();
drawCloneChart();
startDriving();
updateHud();
setHeaderStatus('Simulator ready');
requestAnimationFrame(frame);
