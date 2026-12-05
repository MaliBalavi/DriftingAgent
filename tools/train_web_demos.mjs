#!/usr/bin/env node
// Train the bundled browser demo policies and write docs/js/demo-model.js.
//
// The browser build ships one GA policy per bundled level. This script trains
// several seeds per level with the same small networks the site uses, keeps the
// policy that scores the most checkpoints, and serialises it for the web app.
//
// Usage:
//   node tools/train_web_demos.mjs
//   node tools/train_web_demos.mjs --levels 11,12 --seeds 21,99 --generations 200
//
// Requires Node 18+; no dependencies.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { LEVELS } from '../docs/js/levels.js';
import { Level, calcRewardStage1, calcRewardStage2 } from '../docs/js/world.js';
import { GATrainer, runPolicy } from '../docs/js/agents.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);

function option(name, fallback) {
  const index = args.indexOf(name);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
}

const levelIds = option('--levels', '10,11,12,13').split(',');
const seeds = option('--seeds', '7,21,42,99,123,777,2024')
  .split(',')
  .map((value) => Number.parseInt(value, 10));
const populationSize = Number.parseInt(option('--population', '50'), 10);
const generations = Number.parseInt(option('--generations', '120'), 10);
const stepsPerEpisode = Number.parseInt(option('--steps', '500'), 10);
const output = path.resolve(root, option('--out', 'docs/js/demo-model.js'));

function evaluate(model, level) {
  const result = runPolicy(model, level, {
    maxSteps: 1_500,
    rewardStrategy: calcRewardStage1,
  });
  return {
    score: result.score,
    total: level.checkpoints.length,
    steps: result.steps,
    reward: result.reward,
    crashed: result.terminated,
  };
}

const summary = {};

for (const id of levelIds) {
  const data = LEVELS.find((entry) => String(entry.id) === id);
  if (!data) {
    console.warn(`Skipping level ${id}: not present in docs/js/levels.js`);
    continue;
  }
  const level = Level.fromData(data);
  let best = null;

  for (const seed of seeds) {
    const trainer = new GATrainer({
      levels: [level],
      populationSize,
      generations,
      stepsPerEpisode,
      hidden: [32, 32],
      seed,
      rewardStrategy: calcRewardStage2,
    });
    const start = performance.now();
    const result = await trainer.run({});
    const stats = evaluate(result.model, level);
    const seconds = (performance.now() - start) / 1000;

    console.log(
      `${id} seed ${seed}: ${stats.score}/${stats.total} gates, ` +
        `${stats.steps} steps, reward ${stats.reward.toFixed(2)}, ` +
        `${seconds.toFixed(1)}s`,
    );

    if (
      !best ||
      stats.score > best.stats.score ||
      (stats.score === best.stats.score && stats.reward > best.stats.reward)
    ) {
      best = { seed, model: result.model, fitness: result.fitness, stats };
    }
  }

  if (!best) continue;
  summary[id] = {
    model: best.model.toJSON(),
    meta: {
      levelId: id,
      seed: best.seed,
      fitness: best.fitness,
      score: best.stats.score,
      total: best.stats.total,
      reward: best.stats.reward,
      steps: best.stats.steps,
      crashed: best.stats.crashed,
    },
  };
  console.log(
    `${id}: best seed ${best.seed} -> ${best.stats.score}/${best.stats.total} gates`,
  );
}

const header =
  '// Bundled demo policies, trained with the same GA as the site (stage 2\n' +
  '// reward, 50 individuals, 120 generations). Keyed by the level they were\n' +
  '// trained on. Regenerate with tools/train_web_demos.mjs after changing the\n' +
  '// simulator or levels.\n\n';
fs.writeFileSync(output, `${header}export const DEMO_MODELS = ${JSON.stringify(summary)};\n`);
console.log(`Wrote ${path.relative(root, output)} (${Object.keys(summary).length} levels).`);
