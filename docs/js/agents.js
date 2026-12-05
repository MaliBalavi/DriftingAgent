// Agents: neural policies, the genetic algorithm, behaviour cloning and the
// pure-math wall-clearance controller. Ports of the Python implementations in
// src/drifting_agent/agents/ and src/drifting_agent/training/.

import {
  DEFAULT_SIM_CONFIG,
  INPUT_COUNT,
  REWARD_STAGES,
  STEER_RATE,
  Simulation,
  calcRewardStage1,
} from './world.js';
import { castRay, castRays } from './geometry.js';

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

export function mulberry32(seed) {
  let value = seed >>> 0;
  return function random() {
    value = (value + 0x6d2b79f5) >>> 0;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng = Math.random) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sigmoid(value) {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exp = Math.exp(value);
  return exp / (1 + exp);
}

function shuffle(array, rng) {
  for (let index = array.length - 1; index > 0; index -= 1) {
    const other = Math.floor(rng() * (index + 1));
    const temporary = array[index];
    array[index] = array[other];
    array[other] = temporary;
  }
}

// ---------------------------------------------------------------------------
// Policy network (24 -> hidden -> 4 independent sigmoid outputs)
// ---------------------------------------------------------------------------

export class PolicyNet {
  constructor(inputSize = INPUT_COUNT, hidden = [128, 128, 64], rng = Math.random) {
    this.inputSize = inputSize;
    this.hidden = hidden.slice();
    this.layers = [];

    let previous = inputSize;
    for (const size of [...hidden, 4]) {
      const weights = new Float32Array(previous * size);
      const biases = new Float32Array(size);
      const limit = 1 / Math.sqrt(previous);
      for (let index = 0; index < weights.length; index += 1) {
        weights[index] = (rng() * 2 - 1) * limit;
      }
      for (let index = 0; index < biases.length; index += 1) {
        biases[index] = (rng() * 2 - 1) * limit;
      }
      this.layers.push({ in: previous, out: size, weights, biases });
      previous = size;
    }
  }

  logits(observation) {
    let activation = observation;
    for (let layerIndex = 0; layerIndex < this.layers.length; layerIndex += 1) {
      const layer = this.layers[layerIndex];
      const { in: inputSize, out, weights, biases } = layer;
      const output = new Float32Array(out);
      for (let j = 0; j < out; j += 1) {
        let sum = biases[j];
        const offset = j * inputSize;
        for (let i = 0; i < inputSize; i += 1) {
          sum += weights[offset + i] * activation[i];
        }
        output[j] = sum;
      }
      if (layerIndex < this.layers.length - 1) {
        for (let j = 0; j < out; j += 1) {
          if (output[j] < 0) output[j] = 0;
        }
      }
      activation = output;
    }
    return activation;
  }

  probabilities(observation) {
    const logits = this.logits(observation);
    const probabilities = new Float32Array(logits.length);
    for (let index = 0; index < logits.length; index += 1) {
      probabilities[index] = sigmoid(logits[index]);
    }
    return probabilities;
  }

  forward(observation) {
    return this.probabilities(observation);
  }

  act(observation, threshold = 0.5) {
    const probabilities = this.probabilities(observation);
    return [
      probabilities[0] > threshold,
      probabilities[1] > threshold,
      probabilities[2] > threshold,
      probabilities[3] > threshold,
    ];
  }

  clone() {
    const copy = new PolicyNet(this.inputSize, this.hidden);
    copy.copyFrom(this);
    return copy;
  }

  copyFrom(other) {
    for (let index = 0; index < this.layers.length; index += 1) {
      this.layers[index].weights.set(other.layers[index].weights);
      this.layers[index].biases.set(other.layers[index].biases);
    }
  }

  mutate(rate = 0.05, strength = 0.1, rng = Math.random) {
    for (const layer of this.layers) {
      for (let index = 0; index < layer.weights.length; index += 1) {
        if (rng() < rate) layer.weights[index] += gaussian(rng) * strength;
      }
      for (let index = 0; index < layer.biases.length; index += 1) {
        if (rng() < rate) layer.biases[index] += gaussian(rng) * strength;
      }
    }
  }

  toJSON() {
    return {
      format: 'drifting-agent-policy/1',
      inputSize: this.inputSize,
      hidden: this.hidden.slice(),
      layers: this.layers.map((layer) => ({
        in: layer.in,
        out: layer.out,
        weights: Array.from(layer.weights),
        biases: Array.from(layer.biases),
      })),
    };
  }

  static fromJSON(data) {
    if (!data || !Array.isArray(data.layers)) {
      throw new Error('Not a DriftingAgent policy file.');
    }
    const hidden =
      data.hidden || data.layers.slice(0, -1).map((layer) => layer.out);
    const model = new PolicyNet(data.inputSize || INPUT_COUNT, hidden);
    if (data.layers.length !== model.layers.length) {
      throw new Error('Policy layer count does not match its metadata.');
    }
    data.layers.forEach((layer, index) => {
      const target = model.layers[index];
      const weights = layer.weights || layer.W;
      const biases = layer.biases || layer.b;
      if (!weights || !biases || weights.length !== target.weights.length) {
        throw new Error('Policy layer shapes do not match.');
      }
      target.weights.set(weights);
      target.biases.set(biases);
    });
    return model;
  }
}

// ---------------------------------------------------------------------------
// Pure-math wall-clearance controller (DistanceHeuristic)
// ---------------------------------------------------------------------------

export class DistanceHeuristic {
  constructor({
    brakeMargin = 40,
    brakeSpeedGain = 2,
    lookahead = 120,
    wallWeight = 1,
    goalWeight = 1,
    rayCount = 7,
    rayRange = 2_000,
  } = {}) {
    this.brakeMargin = brakeMargin;
    this.brakeSpeedGain = brakeSpeedGain;
    this.lookahead = lookahead;
    this.wallWeight = wallWeight;
    this.goalWeight = goalWeight;
    this.rayCount = rayCount;
    this.rayRange = rayRange;
  }

  walls(simulation) {
    return simulation.chosenWalls.length ? simulation.chosenWalls : simulation.level.walls;
  }

  clearance(simulation) {
    const car = simulation.car;
    const distances = castRays(
      [car.x, car.y],
      car.ori,
      this.rayCount,
      this.walls(simulation),
      this.rayRange,
    );
    return Math.min(...distances);
  }

  headingClearance(simulation, heading) {
    const car = simulation.car;
    return castRay([car.x, car.y], heading, this.rayRange, this.walls(simulation));
  }

  goalHeading(simulation) {
    const checkpoints = simulation.level.checkpoints;
    if (!checkpoints.length) return null;
    const gate = checkpoints[simulation.checkNumber % checkpoints.length];
    const targetX = 0.5 * (gate.x1 + gate.x2);
    const targetY = 0.5 * (gate.y1 + gate.y2);
    return Math.atan2(targetY - simulation.car.y, targetX - simulation.car.x);
  }

  score(simulation, heading, goal) {
    const clearance = Math.min(this.headingClearance(simulation, heading), this.lookahead);
    let score = (this.wallWeight * clearance) / this.lookahead;
    if (goal !== null) {
      score += (this.goalWeight * (Math.cos(heading - goal) + 1)) / 2;
    }
    return score;
  }

  act(simulation) {
    const car = simulation.car;
    const speed = Math.hypot(car.vx, car.vy);
    const motion = speed > 1e-9 ? Math.atan2(car.vy, car.vx) : car.ori;
    const stopping = this.brakeMargin + speed * this.brakeSpeedGain;
    const brake = speed > 1 && this.headingClearance(simulation, motion) < stopping;

    const goal = this.goalHeading(simulation);
    const headings = [car.ori - STEER_RATE, car.ori, car.ori + STEER_RATE];
    const scores = headings.map((heading) => this.score(simulation, heading, goal));
    let best = 0;
    for (let index = 1; index < scores.length; index += 1) {
      if (scores[index] > scores[best]) best = index;
    }

    return [!brake, brake, best === 0, best === 2];
  }

  runEpisode(simulation, { maxSteps = 1_500 } = {}) {
    let totalReward = 0;
    for (let step = 0; step < maxSteps; step += 1) {
      const result = simulation.step(this.act(simulation));
      totalReward += result.reward;
      if (result.terminated || result.truncated) break;
    }
    return totalReward;
  }
}

// ---------------------------------------------------------------------------
// Genetic algorithm
// ---------------------------------------------------------------------------

export class GAPopulation {
  constructor({
    populationSize = 30,
    hidden = [32, 32],
    inputSize = INPUT_COUNT,
    eliteFraction = 0.2,
    mutationRate = 0.1,
    mutationStrength = 0.2,
    threshold = 0.5,
    seed = 42,
  } = {}) {
    this.rng = mulberry32(seed);
    this.inputSize = inputSize;
    this.hidden = hidden;
    this.eliteFraction = eliteFraction;
    this.mutationRate = mutationRate;
    this.mutationStrength = mutationStrength;
    this.threshold = threshold;
    this.models = Array.from(
      { length: populationSize },
      () => new PolicyNet(inputSize, hidden, this.rng),
    );
    this.fitnesses = new Array(populationSize).fill(0);
    this.generation = 0;
  }

  best() {
    let bestIndex = 0;
    for (let index = 1; index < this.models.length; index += 1) {
      if (this.fitnesses[index] > this.fitnesses[bestIndex]) bestIndex = index;
    }
    return { model: this.models[bestIndex], fitness: this.fitnesses[bestIndex], index: bestIndex };
  }

  meanFitness() {
    const total = this.fitnesses.reduce((sum, value) => sum + value, 0);
    return total / Math.max(1, this.fitnesses.length);
  }

  nextGeneration() {
    const eliteCount = Math.max(1, Math.floor(this.models.length * this.eliteFraction));
    const ranked = this.models
      .map((_, index) => index)
      .sort((a, b) => this.fitnesses[b] - this.fitnesses[a]);
    const elites = ranked.slice(0, eliteCount).map((index) => this.models[index].clone());

    const children = elites.slice();
    while (children.length < this.models.length) {
      const parent = elites[Math.floor(this.rng() * elites.length)];
      const child = parent.clone();
      child.mutate(this.mutationRate, this.mutationStrength, this.rng);
      children.push(child);
    }

    this.models = children;
    this.fitnesses = new Array(this.models.length).fill(0);
    this.generation += 1;
  }
}

export class GATrainer {
  constructor({
    levels,
    populationSize = 24,
    generations = 40,
    stepsPerEpisode = 400,
    hidden = [32, 32],
    eliteFraction = 0.2,
    mutationRate = 0.1,
    mutationStrength = 0.2,
    threshold = 0.5,
    seed = 42,
    rewardStrategy = calcRewardStage1,
  }) {
    if (!levels || levels.length === 0) throw new Error('GA training needs at least one level.');
    this.levels = levels;
    this.generations = generations;
    this.stepsPerEpisode = stepsPerEpisode;
    this.threshold = threshold;
    this.rewardStrategy = rewardStrategy;
    this.population = new GAPopulation({
      populationSize,
      hidden,
      eliteFraction,
      mutationRate,
      mutationStrength,
      threshold,
      seed,
    });
    this.stopped = false;
  }

  stop() {
    this.stopped = true;
  }

  async run({ onGeneration, onProgress } = {}) {
    let bestOverall = { fitness: -Infinity, model: null, generation: -1 };
    const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

    for (let generation = 0; generation < this.generations; generation += 1) {
      if (this.stopped) break;
      let sliceStart = now();

      for (let index = 0; index < this.population.models.length; index += 1) {
        if (this.stopped) break;
        const level = this.levels[(index + generation) % this.levels.length];
        const simulation = new Simulation(level, {
          config: { ...DEFAULT_SIM_CONFIG, maxSteps: this.stepsPerEpisode },
          rewardStrategy: this.rewardStrategy,
        });
        let observation = simulation.reset();
        let fitness = 0;

        for (let step = 0; step < this.stepsPerEpisode; step += 1) {
          const action = this.population.models[index].act(observation, this.threshold);
          const result = simulation.step(action);
          fitness += result.reward;
          observation = result.observation;
          if (result.terminated || result.truncated) break;
        }

        this.population.fitnesses[index] = fitness;
        if (onProgress) {
          onProgress({
            generation,
            generations: this.generations,
            individual: index + 1,
            total: this.population.models.length,
          });
        }

        if (now() - sliceStart > 12) {
          await new Promise((resolve) => setTimeout(resolve, 0));
          sliceStart = now();
        }
      }

      if (this.stopped) break;

      const best = this.population.best();
      const mean = this.population.meanFitness();
      if (best.fitness > bestOverall.fitness) {
        bestOverall = {
          fitness: best.fitness,
          model: best.model.clone(),
          generation,
        };
      }

      if (onGeneration) {
        onGeneration({
          generation,
          generations: this.generations,
          best: best.fitness,
          mean,
          model: best.model.clone(),
          bestOverall: bestOverall.model ? bestOverall.model.clone() : null,
          bestOverallFitness: bestOverall.fitness,
        });
      }

      this.population.nextGeneration();
      await new Promise((resolve) => setTimeout(resolve, 0));
    }

    return {
      ...bestOverall,
      stopped: this.stopped,
      generationsRun: this.population.generation,
    };
  }
}

// ---------------------------------------------------------------------------
// Behaviour cloning (BCEWithLogits + Adam, hand-written for the browser)
// ---------------------------------------------------------------------------

export class CloneTrainer {
  constructor({
    records,
    hidden = [48, 48],
    learningRate = 1e-3,
    batchSize = 64,
    validationFraction = 0.1,
    seed = 42,
    inputSize = INPUT_COUNT,
  }) {
    if (!records || records.length < 2) {
      throw new Error('Behaviour cloning needs at least two recorded frames.');
    }
    this.inputSize = inputSize;
    this.records = records;
    this.batchSize = batchSize;
    this.learningRate = learningRate;
    this.beta1 = 0.9;
    this.beta2 = 0.999;
    this.epsilon = 1e-8;
    this.rng = mulberry32(seed);
    this.model = new PolicyNet(inputSize, hidden, this.rng);
    this.epochsDone = 0;
    this.t = 0;

    const count = records.length;
    this.X = new Float32Array(count * inputSize);
    this.Y = new Float32Array(count * 4);
    for (let index = 0; index < count; index += 1) {
      const record = records[index];
      this.X.set(record.obs, index * inputSize);
      for (let action = 0; action < 4; action += 1) {
        this.Y[index * 4 + action] = record.action[action] ? 1 : 0;
      }
    }

    const indices = Array.from({ length: count }, (_, index) => index);
    shuffle(indices, this.rng);
    let validationCount = Math.floor(count * validationFraction);
    if (count - validationCount < 1) validationCount = 0;
    if (count > 4 && validationCount < 1) validationCount = 1;
    this.valIndices = indices.slice(0, validationCount);
    this.trainIndices = indices.slice(validationCount);

    this.adam = this.model.layers.map((layer) => ({
      mW: new Float32Array(layer.weights.length),
      vW: new Float32Array(layer.weights.length),
      mB: new Float32Array(layer.biases.length),
      vB: new Float32Array(layer.biases.length),
    }));
    this.lastTrainLoss = 0;
  }

  _forwardBatch(indices, start, count) {
    const layers = this.model.layers;
    const activations = [new Float32Array(count * this.inputSize)];
    for (let batch = 0; batch < count; batch += 1) {
      const source = indices[start + batch] * this.inputSize;
      activations[0].set(this.X.subarray(source, source + this.inputSize), batch * this.inputSize);
    }

    for (let layerIndex = 0; layerIndex < layers.length; layerIndex += 1) {
      const { in: inputSize, out, weights, biases } = layers[layerIndex];
      const previous = activations[layerIndex];
      const output = new Float32Array(count * out);
      for (let batch = 0; batch < count; batch += 1) {
        const previousOffset = batch * inputSize;
        const outputOffset = batch * out;
        for (let j = 0; j < out; j += 1) {
          let sum = biases[j];
          const weightOffset = j * inputSize;
          for (let i = 0; i < inputSize; i += 1) {
            sum += weights[weightOffset + i] * previous[previousOffset + i];
          }
          output[outputOffset + j] = sum;
        }
        if (layerIndex < layers.length - 1) {
          for (let j = 0; j < out; j += 1) {
            if (output[outputOffset + j] < 0) output[outputOffset + j] = 0;
          }
        }
      }
      activations.push(output);
    }
    return activations;
  }

  _adamUpdate(layerIndex, gradientWeights, gradientBiases) {
    const layer = this.model.layers[layerIndex];
    const state = this.adam[layerIndex];
    const correction1 = 1 - this.beta1 ** this.t;
    const correction2 = 1 - this.beta2 ** this.t;

    for (let index = 0; index < gradientWeights.length; index += 1) {
      const gradient = gradientWeights[index];
      state.mW[index] = this.beta1 * state.mW[index] + (1 - this.beta1) * gradient;
      state.vW[index] = this.beta2 * state.vW[index] + (1 - this.beta2) * gradient * gradient;
      const mHat = state.mW[index] / correction1;
      const vHat = state.vW[index] / correction2;
      layer.weights[index] -= (this.learningRate * mHat) / (Math.sqrt(vHat) + this.epsilon);
    }

    for (let index = 0; index < gradientBiases.length; index += 1) {
      const gradient = gradientBiases[index];
      state.mB[index] = this.beta1 * state.mB[index] + (1 - this.beta1) * gradient;
      state.vB[index] = this.beta2 * state.vB[index] + (1 - this.beta2) * gradient * gradient;
      const mHat = state.mB[index] / correction1;
      const vHat = state.vB[index] / correction2;
      layer.biases[index] -= (this.learningRate * mHat) / (Math.sqrt(vHat) + this.epsilon);
    }
  }

  _backwardAndUpdate(indices, start, count, activations) {
    const layers = this.model.layers;
    const outputSize = 4;
    const logits = activations[activations.length - 1];
    const delta = new Float32Array(count * outputSize);
    let loss = 0;
    const elements = count * outputSize;

    for (let batch = 0; batch < count; batch += 1) {
      const recordIndex = indices[start + batch];
      const outputOffset = batch * outputSize;
      for (let j = 0; j < outputSize; j += 1) {
        const z = logits[outputOffset + j];
        const target = this.Y[recordIndex * 4 + j];
        loss += Math.max(z, 0) - z * target + Math.log1p(Math.exp(-Math.abs(z)));
        delta[outputOffset + j] = (sigmoid(z) - target) / elements;
      }
    }

    let currentDelta = delta;
    for (let layerIndex = layers.length - 1; layerIndex >= 0; layerIndex -= 1) {
      const { in: inputSize, out, weights } = layers[layerIndex];
      const previous = activations[layerIndex];
      const gradientWeights = new Float32Array(inputSize * out);
      const gradientBiases = new Float32Array(out);

      for (let batch = 0; batch < count; batch += 1) {
        const previousOffset = batch * inputSize;
        const outputOffset = batch * out;
        for (let j = 0; j < out; j += 1) {
          const d = currentDelta[outputOffset + j];
          gradientBiases[j] += d;
          const weightOffset = j * inputSize;
          for (let i = 0; i < inputSize; i += 1) {
            gradientWeights[weightOffset + i] += previous[previousOffset + i] * d;
          }
        }
      }

      let previousDelta = null;
      if (layerIndex > 0) {
        previousDelta = new Float32Array(count * inputSize);
        for (let batch = 0; batch < count; batch += 1) {
          const previousOffset = batch * inputSize;
          const outputOffset = batch * out;
          for (let i = 0; i < inputSize; i += 1) {
            let sum = 0;
            for (let j = 0; j < out; j += 1) {
              sum += weights[j * inputSize + i] * currentDelta[outputOffset + j];
            }
            previousDelta[previousOffset + i] = previous[previousOffset + i] > 0 ? sum : 0;
          }
        }
      }

      this._adamUpdate(layerIndex, gradientWeights, gradientBiases);
      currentDelta = previousDelta;
    }

    return loss / elements;
  }

  _validationLoss() {
    if (this.valIndices.length === 0) return this.lastTrainLoss;
    const activations = this._forwardBatch(this.valIndices, 0, this.valIndices.length);
    const logits = activations[activations.length - 1];
    let loss = 0;
    for (let batch = 0; batch < this.valIndices.length; batch += 1) {
      const recordIndex = this.valIndices[batch];
      for (let j = 0; j < 4; j += 1) {
        const z = logits[batch * 4 + j];
        const target = this.Y[recordIndex * 4 + j];
        loss += Math.max(z, 0) - z * target + Math.log1p(Math.exp(-Math.abs(z)));
      }
    }
    return loss / (this.valIndices.length * 4);
  }

  epoch() {
    shuffle(this.trainIndices, this.rng);
    let totalLoss = 0;

    for (let start = 0; start < this.trainIndices.length; start += this.batchSize) {
      const count = Math.min(this.batchSize, this.trainIndices.length - start);
      this.t += 1;
      const activations = this._forwardBatch(this.trainIndices, start, count);
      totalLoss += this._backwardAndUpdate(this.trainIndices, start, count, activations) * count * 4;
    }

    const trainLoss = totalLoss / Math.max(1, this.trainIndices.length * 4);
    this.lastTrainLoss = trainLoss;
    const valLoss = this._validationLoss();
    this.epochsDone += 1;
    return { trainLoss, valLoss };
  }

  async train({ epochs = 30, onEpoch, shouldStop } = {}) {
    for (let index = 0; index < epochs; index += 1) {
      if (shouldStop && shouldStop()) break;
      const stats = this.epoch();
      if (onEpoch) {
        onEpoch({ epoch: index + 1, epochs, ...stats });
      }
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    return { epochsRun: this.epochsDone, model: this.model };
  }
}

// ---------------------------------------------------------------------------
// Helpers for running a trained policy
// ---------------------------------------------------------------------------

export function runPolicy(
  model,
  level,
  {
    maxSteps = 1_500,
    threshold = 0.5,
    rewardStrategy = calcRewardStage1,
    config = {},
  } = {},
) {
  const simulation = new Simulation(level, {
    config: { ...DEFAULT_SIM_CONFIG, maxSteps, ...config },
    rewardStrategy,
  });
  let observation = simulation.reset();
  let reward = 0;
  let terminated = false;
  let truncated = false;

  for (let step = 0; step < maxSteps; step += 1) {
    const result = simulation.step(model.act(observation, threshold));
    reward += result.reward;
    observation = result.observation;
    terminated = result.terminated;
    truncated = result.truncated;
    if (terminated || truncated) break;
  }

  return {
    reward,
    score: simulation.score,
    steps: simulation.steps,
    terminated,
    truncated,
    simulation,
  };
}

export { REWARD_STAGES };
