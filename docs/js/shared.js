// Shared state, level registry, agent factory and small UI helpers.
// Both the main app and the training panel import from here.

import { LEVELS } from './levels.js';
import * as demoModule from './demo-model.js';
import {
  DEFAULT_SIM_CONFIG,
  Level,
  REWARD_STAGES,
  REWARD_STAGE_NAMES,
  Simulation,
} from './world.js';
import { DistanceHeuristic, PolicyNet } from './agents.js';
import { loadSavedModels } from './store.js';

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

const defaultEntry =
  bundledLevels.find((entry) => entry.id === '11') || bundledLevels[0] || null;

export const DEMO_ENTRIES =
  demoModule.DEMO_MODELS ||
  (demoModule.DEMO_MODEL ? { 11: { model: demoModule.DEMO_MODEL, meta: {} } } : {});

export const state = {
  levels: bundledLevels,
  levelId: defaultEntry ? defaultEntry.id : null,
  stage: 1,
  camera: 'fit',
  showRays: false,
  autoRestart: false,
  keys: new Set(),
  view: null,
  hudTimer: 0,
  toastTimer: null,
  activeTab: 'play',
  saved: loadSavedModels(),
  ga: {
    trainer: null,
    running: false,
    stopRequested: false,
    chart: [],
    bestModel: null,
    bestFitness: null,
    restartToken: 0,
  },
  clone: {
    records: [],
    counts: [0, 0, 0, 0],
    recording: false,
    autoRecording: false,
    trainer: null,
    running: false,
    stopRequested: false,
    chart: [],
    model: null,
    meta: null,
  },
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
    rewardStrategy: REWARD_STAGES[state.stage],
  });
}

export function heuristicParams() {
  const read = (id, fallback) => {
    const element = document.getElementById(id);
    const value = element ? Number.parseFloat(element.value) : Number.NaN;
    return Number.isFinite(value) ? value : fallback;
  };
  return {
    brakeMargin: read('hm', 40),
    brakeSpeedGain: read('hsg', 2),
    lookahead: read('hl', 120),
    wallWeight: read('hww', 1),
    goalWeight: read('hgw', 1),
  };
}

function normaliseDemoEntry(levelId, entry) {
  if (entry && entry.model) return { levelId, ...entry };
  return { levelId, model: entry, meta: {} };
}

export function getDemoEntry() {
  const entries = Object.entries(DEMO_ENTRIES);
  if (!entries.length) return null;
  if (DEMO_ENTRIES[state.levelId]) {
    return normaliseDemoEntry(state.levelId, DEMO_ENTRIES[state.levelId]);
  }
  const [levelId, entry] = entries[0];
  return normaliseDemoEntry(levelId, entry);
}

export function availableAgents() {
  const agents = [{ id: 'heuristic', label: 'Pure-math wall-clearance driver' }];
  const demo = getDemoEntry();
  if (demo) {
    const meta = demo.meta || {};
    const score =
      Number.isFinite(meta.score) && Number.isFinite(meta.total)
        ? ` · best ${meta.score}/${meta.total} gates`
        : '';
    const suffix =
      demo.levelId !== state.levelId ? ` · level ${demo.levelId}` : '';
    agents.push({ id: 'demo', label: `Neural demo${suffix}${score}` });
  }
  if (state.saved.ga) {
    const meta = state.saved.ga.meta || {};
    const fitness = Number.isFinite(meta.fitness) ? meta.fitness.toFixed(1) : '—';
    agents.push({ id: 'ga', label: `GA best · fitness ${fitness}` });
  }
  if (state.saved.clone) {
    const meta = state.saved.clone.meta || {};
    const frames = Number.isFinite(meta.frames) ? meta.frames.toLocaleString() : '0';
    agents.push({ id: 'clone', label: `Behaviour clone · ${frames} frames` });
  }
  state.saved.imported.forEach((entry, index) => {
    agents.push({ id: `imported:${index}`, label: `Imported · ${entry.name}` });
  });
  return agents;
}

export function policyAgent(model, label) {
  return {
    kind: 'policy',
    model,
    label,
    act: (simulation) => model.act(simulation.lastObservation, 0.5),
  };
}

export function buildAgent(id) {
  if (id === 'heuristic') return new DistanceHeuristic(heuristicParams());
  if (id === 'demo') {
    const demo = getDemoEntry();
    return demo ? policyAgent(PolicyNet.fromJSON(demo.model), 'Neural demo') : null;
  }
  if (id === 'ga') {
    return state.saved.ga
      ? policyAgent(PolicyNet.fromJSON(state.saved.ga.model), 'GA best')
      : null;
  }
  if (id === 'clone') {
    return state.saved.clone
      ? policyAgent(PolicyNet.fromJSON(state.saved.clone.model), 'Behaviour clone')
      : null;
  }
  if (id.startsWith('imported:')) {
    const index = Number(id.split(':')[1]);
    const entry = state.saved.imported[index];
    return entry ? policyAgent(PolicyNet.fromJSON(entry.model), entry.name) : null;
  }
  return null;
}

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

export function populateAgentSelect() {
  const select = document.getElementById('agent-select');
  if (!select) return;
  const previous = select.value;
  const agents = availableAgents();
  select.replaceChildren();
  for (const agent of agents) {
    const option = document.createElement('option');
    option.value = agent.id;
    option.textContent = agent.label;
    select.append(option);
  }
  const preferred =
    agents.find((agent) => agent.id === previous)?.id ||
    agents.find((agent) => agent.id === 'demo')?.id ||
    agents[0]?.id ||
    '';
  select.value = preferred;
  updateHeuristicTuningVisibility();
}

export function updateHeuristicTuningVisibility() {
  const tuning = document.getElementById('heuristic-tuning');
  const select = document.getElementById('agent-select');
  if (tuning && select) {
    tuning.classList.toggle('hidden', select.value !== 'heuristic');
  }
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
  if (!badge) return;
  if (state.clone.recording) {
    badge.textContent = `Recording — ${state.clone.records.length.toLocaleString()} frames`;
    return;
  }
  badge.textContent = state.view?.label || 'Ready';
}

export function updateRecBadge() {
  const badge = document.getElementById('rec-badge');
  if (!badge) return;
  badge.classList.toggle('hidden', !state.clone.recording);
  const count = document.getElementById('rec-count');
  if (count) count.textContent = state.clone.records.length.toLocaleString();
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
  setText('hud-stage', `${state.stage} · ${REWARD_STAGE_NAMES[state.stage]}`);
}

export function startManual({ recording = state.clone.recording } = {}) {
  state.clone.recording = recording;
  const simulation = newSimulation();
  state.view = {
    kind: 'manual',
    sim: simulation,
    agent: null,
    agentId: null,
    label: recording ? 'Recording manual drive' : 'Manual drive',
    totalReward: 0,
    ended: false,
    running: true,
    autoRestart: state.autoRestart,
    restartToken: 0,
  };
  hideOverlay();
  updateViewBadge();
  updateRecBadge();
  const pause = document.getElementById('run-pause');
  if (pause) pause.textContent = 'Pause';
}

export function startAgent(agentId) {
  let agent;
  try {
    agent = buildAgent(agentId);
  } catch (error) {
    toast(`Could not load model: ${error.message}`);
    return;
  }
  if (!agent) {
    toast('That model is not available. Train or import one first.');
    return;
  }
  const label = availableAgents().find((entry) => entry.id === agentId)?.label || 'Agent';
  const simulation = newSimulation();
  state.view = {
    kind: 'agent',
    sim: simulation,
    agent,
    agentId,
    label,
    totalReward: 0,
    ended: false,
    running: true,
    autoRestart: state.autoRestart,
    restartToken: 0,
  };
  hideOverlay();
  updateViewBadge();
  const pause = document.getElementById('run-pause');
  if (pause) pause.textContent = 'Pause';
  setHeaderStatus(`Running ${label}`);
}

export function startPreview(agent, label) {
  const simulation = newSimulation();
  state.view = {
    kind: 'preview',
    sim: simulation,
    agent,
    agentId: null,
    label,
    totalReward: 0,
    ended: false,
    running: true,
    autoRestart: true,
    restartToken: 0,
  };
  hideOverlay();
  updateViewBadge();
}

export function restartCurrentView() {
  const view = state.view;
  if (!view) {
    startManual();
    return;
  }
  if (view.kind === 'manual') {
    startManual({ recording: state.clone.recording });
    return;
  }
  if (view.kind === 'agent') {
    startAgent(view.agentId);
    return;
  }
  if (view.kind === 'preview') {
    view.restartToken = (view.restartToken || 0) + 1;
    view.sim = newSimulation(selectedLevel());
    view.totalReward = 0;
    view.ended = false;
    view.running = true;
    hideOverlay();
    updateViewBadge();
    return;
  }
  startManual();
}
