// Training panels: genetic algorithm, behaviour cloning, recording and the
// pure-math auto-recorder.

import { drawChart } from './charts.js';
import { saveSavedModels } from './store.js';
import { CloneTrainer, DistanceHeuristic, GATrainer, runPolicy } from './agents.js';
import { REWARD_STAGES } from './world.js';
import {
  newSimulation,
  populateAgentSelect,
  selectedLevel,
  selectedLevelName,
  setHeaderStatus,
  startManual,
  startPreview,
  state,
  toast,
  updateRecBadge,
  updateViewBadge,
} from './shared.js';

const MAX_RECORDS = 40_000;

function setText(id, text) {
  const element = document.getElementById(id);
  if (element) element.textContent = text;
}

function setDisabled(id, disabled) {
  const element = document.getElementById(id);
  if (element) element.disabled = disabled;
}

function setProgress(id, percent) {
  const element = document.getElementById(id);
  if (element) element.style.width = `${Math.max(0, Math.min(100, percent))}%`;
}

function clampInt(id, minimum, maximum, fallback) {
  const element = document.getElementById(id);
  let value = Number.parseInt(element?.value ?? '', 10);
  if (!Number.isFinite(value)) value = fallback;
  value = Math.max(minimum, Math.min(maximum, value));
  if (element) element.value = String(value);
  return value;
}

function clampFloat(id, minimum, maximum, fallback) {
  const element = document.getElementById(id);
  let value = Number.parseFloat(element?.value ?? '');
  if (!Number.isFinite(value)) value = fallback;
  value = Math.max(minimum, Math.min(maximum, value));
  if (element) element.value = String(value);
  return value;
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

export function updateRecordStats() {
  const total = state.clone.records.length;
  const percentage = (value) => (total ? `${Math.round((value / total) * 100)}%` : '0%');
  setText('clone-frames', total.toLocaleString());
  setText('clone-gas', percentage(state.clone.counts[0]));
  setText('clone-steer', percentage(state.clone.counts[2] + state.clone.counts[3]));
  setText('clone-brake', percentage(state.clone.counts[1]));
  updateRecBadge();
  if (state.clone.recording) updateViewBadge();
}

export function pushRecord(observation, action) {
  if (state.clone.records.length >= MAX_RECORDS) {
    stopRecording();
    toast('Recording limit reached (40,000 frames). Train a model or clear the data.');
    return;
  }
  state.clone.records.push({
    obs: Float32Array.from(observation),
    action: action.map(Boolean),
  });
  for (let index = 0; index < 4; index += 1) {
    if (action[index]) state.clone.counts[index] += 1;
  }
  if (state.clone.records.length % 10 === 0) updateRecordStats();
}

export function startRecording() {
  if (state.clone.autoRecording) {
    toast('Stop auto-recording first.');
    return;
  }
  if (state.clone.running) {
    toast('Stop clone training first.');
    return;
  }
  state.clone.recording = true;
  startManual({ recording: true });
  updateRecordStats();
  updateCloneUI();
  setHeaderStatus('Recording manual drive');
  toast('Recording started — drive with WASD, then press Stop recording.');
}

export function stopRecording() {
  if (!state.clone.recording) return;
  state.clone.recording = false;
  if (state.view?.kind === 'manual') {
    state.view.label = 'Manual drive';
  }
  updateRecordStats();
  updateCloneUI();
  updateViewBadge();
  setHeaderStatus('Simulator ready');
}

export function clearRecords() {
  if (state.clone.running || state.clone.autoRecording) {
    toast('Stop the current activity first.');
    return;
  }
  state.clone.records = [];
  state.clone.counts = [0, 0, 0, 0];
  updateRecordStats();
  updateCloneUI();
  toast('Recorded data cleared.');
}

export async function autoRecord() {
  if (state.clone.autoRecording) {
    state.clone.autoRecording = false;
    setHeaderStatus('Stopping auto-record…');
    return;
  }
  if (state.clone.running) {
    toast('Stop clone training first.');
    return;
  }
  if (state.clone.recording) stopRecording();

  state.clone.autoRecording = true;
  updateCloneUI();

  const target = 3_000;
  const levels = state.levels.map((entry) => entry.level);
  if (!levels.length) {
    state.clone.autoRecording = false;
    updateCloneUI();
    return;
  }

  let levelIndex = 0;
  let simulation = newSimulation(levels[levelIndex]);
  const heuristic = new DistanceHeuristic();
  const startCount = state.clone.records.length;
  let collected = 0;

  startPreview(new DistanceHeuristic(), 'Auto-recording (pure-math)');

  for (let step = 0; step < target && state.clone.autoRecording; step += 1) {
    const action = heuristic.act(simulation);
    pushRecord(simulation.lastObservation, action);
    const result = simulation.step(action);
    collected += 1;
    if (result.terminated || result.truncated) {
      levelIndex = (levelIndex + 1) % levels.length;
      simulation = newSimulation(levels[levelIndex]);
    }
    if (step % 200 === 0) {
      setHeaderStatus(`Auto-recording ${step.toLocaleString()} / ${target.toLocaleString()} frames…`);
      updateRecordStats();
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  state.clone.autoRecording = false;
  updateRecordStats();
  updateCloneUI();
  if (state.view?.kind === 'preview' && state.view.label.startsWith('Auto-recording')) {
    state.view.label = 'Pure-math preview';
    updateViewBadge();
  }
  setHeaderStatus('Simulator ready');
  toast(
    collected > 0
      ? `Collected ${collected.toLocaleString()} frames from the pure-math driver.`
      : 'Auto-record stopped.',
  );
  if (state.clone.records.length > startCount) {
    setText('clone-frames', state.clone.records.length.toLocaleString());
  }
}

// ---------------------------------------------------------------------------
// UI state
// ---------------------------------------------------------------------------

export function updateGAUI() {
  const running = state.ga.running;
  setDisabled('ga-start', running);
  setDisabled('ga-stop', !running);
  for (const id of ['ga-pop', 'ga-gens', 'ga-steps', 'ga-level-mode']) {
    setDisabled(id, running);
  }
  setDisabled('ga-use', running || !state.saved.ga);
}

export function updateCloneUI() {
  setDisabled('rec-start', state.clone.recording || state.clone.autoRecording);
  setDisabled('rec-stop', !state.clone.recording);
  setDisabled('auto-record', state.clone.running);
  setDisabled('clear-records', state.clone.running || state.clone.autoRecording);
  setDisabled(
    'clone-train',
    state.clone.running || state.clone.autoRecording || state.clone.records.length < 2,
  );
  setDisabled('clone-stop', !state.clone.running);
  setDisabled('clone-epochs', state.clone.running);
  setDisabled('clone-lr', state.clone.running);
  setDisabled('clone-use', !state.saved.clone);
  const autoButton = document.getElementById('auto-record');
  if (autoButton) {
    autoButton.textContent = state.clone.autoRecording
      ? 'Stop auto-record'
      : 'Auto-record pure-math';
  }
}

export function drawGAChart() {
  const canvas = document.getElementById('ga-chart');
  if (!canvas) return;
  drawChart(canvas, state.ga.chart, [
    { key: 'best', color: '#22d3ee', label: 'best' },
    { key: 'mean', color: '#a78bfa', label: 'mean' },
  ]);
}

export function drawCloneChart() {
  const canvas = document.getElementById('clone-chart');
  if (!canvas) return;
  drawChart(canvas, state.clone.chart, [
    { key: 'trainLoss', color: '#22d3ee', label: 'train' },
    { key: 'valLoss', color: '#a78bfa', label: 'validation' },
  ]);
}

// ---------------------------------------------------------------------------
// Genetic algorithm
// ---------------------------------------------------------------------------

export async function startGATraining() {
  if (state.ga.running) return;
  if (state.clone.running) {
    state.clone.stopRequested = true;
    state.clone.trainer?.stop();
    toast('Stopped imitation training to start GA training.');
  }
  if (state.clone.autoRecording) state.clone.autoRecording = false;

  const populationSize = clampInt('ga-pop', 8, 100, 24);
  const generations = clampInt('ga-gens', 1, 500, 40);
  const stepsPerEpisode = clampInt('ga-steps', 100, 2_000, 400);
  const levelMode = document.getElementById('ga-level-mode')?.value || 'all';
  const levels =
    levelMode === 'current'
      ? [selectedLevel()]
      : state.levels.map((entry) => entry.level);

  state.ga.running = true;
  state.ga.stopRequested = false;
  state.ga.chart = [];
  state.ga.bestModel = null;
  state.ga.bestFitness = null;
  state.ga.trainer = new GATrainer({
    levels,
    populationSize,
    generations,
    stepsPerEpisode,
    hidden: [32, 32],
    seed: Date.now() & 0xffffffff,
    rewardStrategy: REWARD_STAGES[state.stage],
  });

  setText('ga-gen', `0 / ${generations}`);
  setText('ga-best', '—');
  setText('ga-mean', '—');
  setProgress('ga-progress', 0);
  drawGAChart();
  updateGAUI();

  const proxy = {
    act: (simulation) =>
      state.ga.bestModel
        ? state.ga.bestModel.act(simulation.lastObservation, 0.5)
        : [false, false, false, false],
  };
  startPreview(proxy, 'GA training preview');

  let lastProgressUpdate = 0;
  let result = null;

  try {
    result = await state.ga.trainer.run({
      onProgress: ({ generation, generations: total, individual, total: count }) => {
        const now = performance.now();
        if (now - lastProgressUpdate < 100) return;
        lastProgressUpdate = now;
        const fraction = (generation + individual / count) / total;
        setProgress('ga-progress', fraction * 100);
        setText('ga-gen', `${generation + 1} / ${total} · ${individual}/${count}`);
      },
      onGeneration: ({ generation, generations: total, best, mean, model }) => {
        state.ga.chart.push({ best, mean });
        state.ga.bestModel = model;
        state.ga.bestFitness = best;
        setText('ga-gen', `${generation + 1} / ${total}`);
        setText('ga-best', best.toFixed(2));
        setText('ga-mean', mean.toFixed(2));
        setProgress('ga-progress', ((generation + 1) / total) * 100);
        drawGAChart();

        if (state.view?.kind === 'preview' && state.view.label.startsWith('GA')) {
          state.view.sim = newSimulation();
          state.view.totalReward = 0;
          state.view.ended = false;
          state.view.running = true;
        }
      },
    });
  } catch (error) {
    toast(`GA training failed: ${error.message}`);
  } finally {
    state.ga.running = false;
    state.ga.trainer = null;
    updateGAUI();
  }

  if (result?.model) {
    state.ga.bestModel = result.model;
    state.ga.bestFitness = result.fitness;
    state.saved.ga = {
      model: result.model.toJSON(),
      meta: {
        fitness: result.fitness,
        generations: result.generationsRun,
        levelMode,
        levelId: state.levelId,
        levelName: levelMode === 'current' ? selectedLevelName() : 'all levels',
        population: populationSize,
        steps: stepsPerEpisode,
        date: Date.now(),
      },
    };
    if (!saveSavedModels(state.saved)) {
      toast('GA model trained, but localStorage could not save it — export it to keep it.');
    }
    populateAgentSelect();
    updateGAUI();

    const evaluation = runPolicy(result.model, selectedLevel(), {
      maxSteps: 1_500,
      rewardStrategy: REWARD_STAGES[state.stage],
    });
    toast(
      `GA finished — best fitness ${result.fitness.toFixed(2)}; ` +
        `${evaluation.score}/${selectedLevel().checkpoints.length} gates on ${selectedLevelName()}.`,
    );

    if (state.view?.kind === 'preview' && state.view.label.startsWith('GA')) {
      state.view.label = 'GA best preview';
      state.view.sim = newSimulation();
      state.view.totalReward = 0;
      state.view.ended = false;
      state.view.running = true;
      updateViewBadge();
    }
  } else if (result?.stopped) {
    toast('GA training stopped before the first generation completed.');
  }

  setHeaderStatus('Simulator ready');
  updateGAUI();
}

export function stopGATraining() {
  if (!state.ga.running) return;
  state.ga.stopRequested = true;
  state.ga.trainer?.stop();
  setHeaderStatus('Stopping GA training…');
}

// ---------------------------------------------------------------------------
// Behaviour cloning
// ---------------------------------------------------------------------------

export async function startCloneTraining() {
  if (state.clone.running) return;
  if (state.clone.autoRecording) state.clone.autoRecording = false;
  if (state.clone.records.length < 10) {
    toast('Record at least a few frames first (or use Auto-record).');
    return;
  }
  if (state.ga.running) {
    state.ga.stopRequested = true;
    state.ga.trainer?.stop();
    toast('Stopped GA training to start imitation training.');
  }

  const epochs = clampInt('clone-epochs', 1, 500, 40);
  const learningRate = clampFloat('clone-lr', 0.0001, 0.01, 0.001);

  state.clone.running = true;
  state.clone.stopRequested = false;
  state.clone.chart = [];
  state.clone.trainer = new CloneTrainer({
    records: state.clone.records,
    hidden: [48, 48],
    learningRate,
    batchSize: 64,
    seed: Date.now() & 0xffffffff,
  });

  setText('clone-epoch', `0 / ${epochs}`);
  setText('clone-loss', '—');
  setText('clone-val', '—');
  setProgress('clone-progress', 0);
  drawCloneChart();
  updateCloneUI();

  const proxy = {
    act: (simulation) => {
      const model =
        state.clone.running && state.clone.trainer
          ? state.clone.trainer.model
          : state.clone.model;
      return model
        ? model.act(simulation.lastObservation, 0.5)
        : [false, false, false, false];
    },
  };
  startPreview(proxy, 'Clone training preview');

  let result = null;
  try {
    result = await state.clone.trainer.train({
      epochs,
      shouldStop: () => state.clone.stopRequested,
      onEpoch: ({ epoch, epochs: total, trainLoss, valLoss }) => {
        state.clone.chart.push({ trainLoss, valLoss });
        setText('clone-epoch', `${epoch} / ${total}`);
        setText('clone-loss', trainLoss.toFixed(4));
        setText('clone-val', valLoss.toFixed(4));
        setProgress('clone-progress', (epoch / total) * 100);
        drawCloneChart();
      },
    });
  } catch (error) {
    toast(`Clone training failed: ${error.message}`);
  } finally {
    state.clone.running = false;
    state.clone.trainer = null;
    updateCloneUI();
  }

  if (result?.model) {
    state.clone.model = result.model;
    const lastPoint = state.clone.chart[state.clone.chart.length - 1];
    state.clone.meta = {
      frames: state.clone.records.length,
      epochs: result.epochsRun,
      loss: lastPoint ? lastPoint.trainLoss : null,
      date: Date.now(),
    };
    state.saved.clone = {
      model: result.model.toJSON(),
      meta: state.clone.meta,
    };
    if (!saveSavedModels(state.saved)) {
      toast('Clone model trained, but localStorage could not save it — export it to keep it.');
    }
    populateAgentSelect();
    updateCloneUI();

    const evaluation = runPolicy(result.model, selectedLevel(), {
      maxSteps: 1_500,
      rewardStrategy: REWARD_STAGES[state.stage],
    });
    toast(
      `Clone trained on ${state.clone.records.length.toLocaleString()} frames — ` +
        `${evaluation.score}/${selectedLevel().checkpoints.length} gates on ${selectedLevelName()}.`,
    );

    if (state.view?.kind === 'preview' && state.view.label.startsWith('Clone')) {
      state.view.label = 'Clone preview';
      state.view.sim = newSimulation();
      state.view.totalReward = 0;
      state.view.ended = false;
      state.view.running = true;
      updateViewBadge();
    }
  }

  setHeaderStatus('Simulator ready');
  updateCloneUI();
}

export function stopCloneTraining() {
  if (!state.clone.running) return;
  state.clone.stopRequested = true;
  state.clone.trainer?.stop();
  setHeaderStatus('Stopping imitation training…');
}
