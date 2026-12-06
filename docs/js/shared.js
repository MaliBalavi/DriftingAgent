// Shared state, level/model registries and UI helpers for the model viewer.
// The website only runs saved policies; training lives in the Python package
// and in tools/train_web_demos.mjs.

import { LEVELS } from './levels.js';
import * as demoModule from './demo-model.js';
import {
  DEFAULT_SIM_CONFIG,
  Level,
  REWARD_STAGES,
  Simulation,
} from './world.js';
import { DistanceHeuristic, PolicyNet } from './agents.js';
import { loadSavedModels } from './store.js';

// The viewer always uses the balanced reward stage, matching the bundled demos.
const VIEW_REWARD_STAGE = 1;

const bundledLevels = LEVELS.map((data) => {
  const id = String(data.id);
  const rawName = String(data.name || '').trim();
  const generic = !rawName || rawName === id || /^level[-_ ]?\d+$/i.test(rawName);
  return {
    id,
    label: generic ? `Level ${id}` : rawName,
    level: Level.fromData(data),
    source: 'bundled',
  };
});

const defaultLevel =
  bundledLevels.find((entry) => entry.id === '11') || bundledLevels[0] || null;

export const DEMO_ENTRIES =
  demoModule.DEMO_MODELS ||
  (demoModule.DEMO_MODEL ? { 11: { model: demoModule.DEMO_MODEL, meta: {} } } : {});

export const state = {
  levels: bundledLevels,
  levelId: defaultLevel ? defaultLevel.id : null,
  modelId: null,
  camera: 'fit',
  showRays: false,
  view: null,
  activeTab: 'run',
  saved: loadSavedModels(),
  toastTimer: null,
};

export function selectedLevelEntry() {
  return state.levels.find((entry) => entry.id === state.levelId) || state.levels[0];
}

export function selectedLevel() {
  return selectedLevelEntry().level;
}

export function selectedLevelName() {
  return selectedLevelEntry().label;
}

export function newSimulation(level = selectedLevel()) {
  return new Simulation(level, {
    config: { ...DEFAULT_SIM_CONFIG, maxSteps: 1_500 },
    rewardStrategy: REWARD_STAGES[VIEW_REWARD_STAGE],
  });
}

// ---------------------------------------------------------------------------
// Model registry
// ---------------------------------------------------------------------------

function gateCount(meta) {
  if (Number.isFinite(meta.score) && Number.isFinite(meta.total)) {
    return `${meta.score}/${meta.total} gates`;
  }
  return '';
}

function demoModels() {
  return Object.entries(DEMO_ENTRIES)
    .map(([levelId, raw]) => {
      const entry = raw && raw.model ? raw : { model: raw, meta: {} };
      const meta = entry.meta || {};
      const score = gateCount(meta);
      return {
        id: `demo:${levelId}`,
        kind: 'demo',
        levelId,
        label: `GA demo · trained on level ${levelId}${score ? ` · ${score}` : ''}`,
        shortLabel: `GA demo · level ${levelId}`,
        model: entry.model,
        meta,
      };
    })
    .sort((a, b) => Number(a.levelId) - Number(b.levelId));
}

export function availableModels() {
  const models = [
    {
      id: 'heuristic',
      kind: 'heuristic',
      label: 'Pure-math wall-clearance driver',
      shortLabel: 'Pure-math driver',
      meta: {},
    },
  ];

  models.push(...demoModels());

  if (state.saved.ga) {
    const meta = state.saved.ga.meta || {};
    const fitness = Number.isFinite(meta.fitness) ? ` · fitness ${meta.fitness.toFixed(1)}` : '';
    models.push({
      id: 'ga',
      kind: 'saved',
      label: `Saved GA model${fitness}`,
      shortLabel: 'Saved GA model',
      model: state.saved.ga.model,
      meta,
    });
  }

  if (state.saved.clone) {
    const meta = state.saved.clone.meta || {};
    const frames = Number.isFinite(meta.frames) ? ` · ${meta.frames.toLocaleString()} frames` : '';
    models.push({
      id: 'clone',
      kind: 'saved',
      label: `Saved imitation model${frames}`,
      shortLabel: 'Saved imitation model',
      model: state.saved.clone.model,
      meta,
    });
  }

  state.saved.imported.forEach((entry, index) => {
    const name = entry.name || `imported model ${index + 1}`;
    models.push({
      id: `imported:${index}`,
      kind: 'imported',
      label: `Imported · ${name}`,
      shortLabel: name,
      model: entry.model,
      meta: entry.meta || {},
    });
  });

  return models;
}

export function modelEntry(modelId = state.modelId) {
  return availableModels().find((entry) => entry.id === modelId) || null;
}

function defaultModelId() {
  const models = availableModels();
  const preferred = `demo:${state.levelId}`;
  if (models.some((entry) => entry.id === preferred)) return preferred;
  return models.find((entry) => entry.kind === 'demo')?.id || models[0]?.id || null;
}

function policyAgent(model, label, meta) {
  return {
    kind: 'policy',
    model,
    label,
    meta,
    act: (simulation) => model.act(simulation.lastObservation, 0.5),
  };
}

export function buildAgent(modelId) {
  const entry = modelEntry(modelId);
  if (!entry) return null;
  if (entry.kind === 'heuristic') return new DistanceHeuristic();
  return policyAgent(PolicyNet.fromJSON(entry.model), entry.label, entry.meta);
}

// ---------------------------------------------------------------------------
// Level and model selectors
// ---------------------------------------------------------------------------

export function populateLevelSelect() {
  const select = document.getElementById('level-select');
  if (!select) return;
  select.replaceChildren();
  for (const entry of state.levels) {
    const option = document.createElement('option');
    option.value = entry.id;
    option.textContent = `${entry.label} · ${entry.level.walls.length} walls · ${entry.level.checkpoints.length} gates`;
    select.append(option);
  }
  if (state.levelId) select.value = state.levelId;
}

export function populateModelSelect() {
  const select = document.getElementById('model-select');
  if (!select) return;
  const models = availableModels();
  const previous = state.modelId || select.value;
  select.replaceChildren();
  for (const entry of models) {
    const option = document.createElement('option');
    option.value = entry.id;
    option.textContent = entry.label;
    select.append(option);
  }
  const preferred =
    models.find((entry) => entry.id === previous)?.id ||
    defaultModelId() ||
    '';
  state.modelId = preferred || null;
  select.value = preferred;
  updateModelInfo();
}

function addMetaRow(list, term, value) {
  if (value === null || value === undefined || value === '') return;
  const dt = document.createElement('dt');
  dt.textContent = term;
  const dd = document.createElement('dd');
  dd.textContent = value;
  list.append(dt, dd);
}

export function updateModelInfo() {
  const container = document.getElementById('model-info');
  if (!container) return;
  container.replaceChildren();

  const entry = modelEntry();
  if (!entry) return;

  const list = document.createElement('dl');
  list.className = 'meta-grid';
  const meta = entry.meta || {};

  if (entry.kind === 'heuristic') {
    addMetaRow(list, 'Type', 'Pure-math controller');
    addMetaRow(list, 'Model file', 'None — braking and steering are rule-based');
    addMetaRow(list, 'Parameters', 'Fixed defaults');
  } else if (entry.kind === 'demo') {
    addMetaRow(list, 'Type', 'GA neural policy');
    addMetaRow(list, 'Trained on', `Level ${entry.levelId}`);
    addMetaRow(list, 'Demo score', gateCount(meta));
    if (Number.isFinite(meta.fitness)) {
      addMetaRow(list, 'Training fitness', meta.fitness.toFixed(1));
    }
    if (Number.isFinite(meta.seed)) addMetaRow(list, 'Seed', String(meta.seed));
    if (Number.isFinite(meta.reward)) {
      addMetaRow(list, 'Demo run reward', meta.reward.toFixed(2));
    }
    if (Number.isFinite(meta.steps)) {
      addMetaRow(
        list,
        'Demo run length',
        `${meta.steps} steps${meta.crashed ? ' · crashed' : ''}`,
      );
    }
  } else {
    addMetaRow(list, 'Type', entry.kind === 'imported' ? 'Imported policy' : 'Saved policy');
    if (Number.isFinite(meta.fitness)) {
      addMetaRow(list, 'Fitness', meta.fitness.toFixed(1));
    }
    if (Number.isFinite(meta.frames)) {
      addMetaRow(list, 'Demonstration frames', meta.frames.toLocaleString());
    }
    if (meta.levelName) addMetaRow(list, 'Trained on', meta.levelName);
  }

  const level = selectedLevel();
  addMetaRow(
    list,
    'Selected level',
    `${selectedLevelName()} · ${level.walls.length} walls · ${level.checkpoints.length} gates`,
  );
  container.append(list);
}

export function setHeaderStatus(text) {
  const element = document.getElementById('header-status');
  if (element) element.textContent = text;
}

export function toast(message) {
  const element = document.getElementById('toast');
  if (!element) return;
  element.textContent = message;
  element.classList.add('show');
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => element.classList.remove('show'), 4200);
}

export function showOverlay(title, text) {
  const overlay = document.getElementById('overlay');
  if (!overlay) return;
  document.getElementById('overlay-title').textContent = title;
  document.getElementById('overlay-text').textContent = text;
  overlay.classList.remove('hidden');
}

export function hideOverlay() {
  const overlay = document.getElementById('overlay');
  if (overlay) overlay.classList.add('hidden');
}

export function updateViewBadge() {
  const badge = document.getElementById('view-badge');
  if (badge) badge.textContent = state.view?.label || 'Ready';
}

export function setRunPauseLabel(text) {
  const pause = document.getElementById('run-pause');
  if (pause) pause.textContent = text;
}

export function updateHud() {
  const view = state.view;
  const simulation = view?.sim || null;
  const speed = simulation ? Math.hypot(simulation.car.vx, simulation.car.vy) : 0;
  const totalGates = simulation ? simulation.level.checkpoints.length : 0;
  const setText = (id, text) => {
    const element = document.getElementById(id);
    if (element) element.textContent = text;
  };

  setText('hud-speed', speed.toFixed(1));
  setText('hud-steps', simulation ? String(simulation.steps) : '0');
  setText('hud-score', simulation ? String(simulation.score) : '0');
  setText(
    'hud-gate',
    simulation && totalGates
      ? `${(simulation.checkNumber % totalGates) + 1} / ${totalGates}`
      : '—',
  );
  setText('hud-reward', view ? view.totalReward.toFixed(3) : '0.000');
}

// ---------------------------------------------------------------------------
// Run control and headless evaluation
// ---------------------------------------------------------------------------

export function startModel(modelId = state.modelId, { announce = true } = {}) {
  const entry = modelEntry(modelId);
  if (!entry) {
    toast('That model is not available.');
    return null;
  }

  let agent;
  try {
    agent = buildAgent(entry.id);
  } catch (error) {
    toast(`Could not load model: ${error.message}`);
    return null;
  }
  if (!agent) {
    toast('That model is not available.');
    return null;
  }

  state.modelId = entry.id;
  state.view = {
    kind: 'model',
    sim: newSimulation(),
    agent,
    modelId: entry.id,
    label: entry.shortLabel,
    totalReward: 0,
    ended: false,
    running: true,
    restartToken: 0,
  };

  hideOverlay();
  updateViewBadge();
  setRunPauseLabel('Pause');
  if (announce) {
    setHeaderStatus(`Running ${entry.shortLabel} on ${selectedLevelName()}`);
  }
  return state.view;
}

export function restartCurrentView() {
  const view = state.view;
  startModel(view?.modelId || state.modelId);
}

export function evaluateModel(modelId, level = selectedLevel()) {
  const entry = modelEntry(modelId);
  if (!entry) return null;

  let agent;
  try {
    agent = buildAgent(modelId);
  } catch {
    return null;
  }
  if (!agent) return null;

  const simulation = newSimulation(level);
  let reward = 0;
  let result = null;
  for (let step = 0; step < simulation.config.maxSteps; step += 1) {
    result = simulation.step(agent.act(simulation));
    reward += result.reward;
    if (result.terminated || result.truncated) break;
  }

  return {
    modelId,
    label: entry.label,
    shortLabel: entry.shortLabel,
    score: simulation.score,
    total: level.checkpoints.length,
    steps: simulation.steps,
    reward,
    crashed: Boolean(result?.terminated),
  };
}

export function compareModels(level = selectedLevel()) {
  return availableModels()
    .map((entry) => evaluateModel(entry.id, level))
    .filter(Boolean)
    .sort((a, b) => b.score - a.score || b.reward - a.reward);
}
