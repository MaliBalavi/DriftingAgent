// World model: track, car physics, rewards and the simulation loop.
// A direct port of src/drifting_agent/{world,rewards,config}.py so the browser
// demo behaves like the Python simulator.

import {
  Segment,
  castRays,
  cornerSegments,
  quadrantFlags,
  rotatedCorners,
  selectByQuadrants,
  clamp,
} from './geometry.js';

export const STEER_RATE = 0.05;
export const SCALE = 0.005;

export const MAX_CAR_MASS = 100;
export const MAX_CAR_LENGTH = 200;
export const MAX_CAR_WIDTH = 100;
export const MAX_CAR_FRICTION = 200;
export const MAX_CAR_BRAKE_MULTIPLIER = 120;
export const MAX_CAR_PULL = 10_000;
export const MAX_CAR_VX = 1_000;
export const MAX_CAR_VY = 1_000;

export const RAY_RANGE = 2_000;
export const RAY_COUNT = 7;
export const INPUT_COUNT = 24;

export const DEFAULT_CAR = {
  mass: 5,
  length: 40,
  width: 20,
  color: [100, 200, 255],
  pull: 1_500,
  friction: 10,
  brakeMultiplier: 5,
  location: [0, 0, 0],
};

export const DEFAULT_SIM_CONFIG = {
  rayCount: RAY_COUNT,
  maxSteps: 1_500,
  rayRange: RAY_RANGE,
  useQuadrant: true,
};

export const REWARD_STAGE_NAMES = ['Warm-up', 'Balanced', 'Fine-tune'];

export function calcRewardStage0({ minWallDistance, velocityScalar, checkpointActivated }) {
  let reward = 0;
  if (minWallDistance < 20) reward -= (20 - minWallDistance) * 0.2;
  reward += velocityScalar * 0.5;
  if (checkpointActivated) reward += 10;
  return reward * SCALE;
}

export function calcRewardStage1({ minWallDistance, velocityScalar, crashed, checkpointActivated }) {
  let reward = 0;
  reward += velocityScalar * 0.2;
  if (minWallDistance < 25) reward -= (25 - minWallDistance) * 1.5;
  if (checkpointActivated) reward += 50;
  if (crashed) reward -= 10;
  return reward * SCALE;
}

export function calcRewardStage2({ minWallDistance, velocityScalar, crashed, checkpointActivated }) {
  let reward = 0;
  const safeDistance = 20;
  if (minWallDistance < safeDistance) reward -= (safeDistance - minWallDistance) * 2;
  reward += velocityScalar * (minWallDistance >= safeDistance ? 4 : 1);
  if (checkpointActivated) reward += 250;
  if (crashed) reward -= 50;
  return reward * SCALE;
}

export const REWARD_STAGES = [calcRewardStage0, calcRewardStage1, calcRewardStage2];

export class Level {
  constructor({
    walls = [],
    checkpoints = [],
    backgroundColor = [0, 0, 0],
    proportions = [2_000, 1_200],
    fps = 60,
    gravity = 9.81,
    location = [100, 100, Math.PI / 2],
    name = 'unnamed',
  } = {}) {
    this.walls = walls;
    this.checkpoints = checkpoints;
    this.backgroundColor = backgroundColor;
    this.proportions = proportions;
    this.fps = fps;
    this.gravity = gravity;
    this.location = location;
    this.name = name;

    // Quadrant membership of every wall, precomputed like Level.boolean_walls.
    this.wallQuadrants = this.walls.map((wall) => {
      const a = quadrantFlags(wall.x1, wall.y1, proportions[0], proportions[1]);
      const b = quadrantFlags(wall.x2, wall.y2, proportions[0], proportions[1]);
      return [a[0] || b[0], a[1] || b[1], a[2] || b[2], a[3] || b[3]];
    });
  }

  static fromData(data) {
    return new Level({
      walls: (data.walls || []).map(
        (wall) => new Segment(wall.x1, wall.y1, wall.x2, wall.y2, wall.turned ?? true),
      ),
      checkpoints: (data.checkpoints || []).map(
        (gate) => new Segment(gate.x1, gate.y1, gate.x2, gate.y2, gate.turned ?? true),
      ),
      backgroundColor: data.background_color || data.backgroundColor || [0, 0, 0],
      proportions: data.proportions || [2_000, 1_200],
      fps: data.fps ?? 60,
      gravity: data.gravity ?? 9.81,
      location: data.location || [100, 100, Math.PI / 2],
      name: data.name || 'unnamed',
    });
  }
}

export class Car {
  constructor(spec = DEFAULT_CAR) {
    this.spec = spec;
    this.friction = spec.friction;
    this.baseFriction = spec.friction;
    this.reset(spec.location);
  }

  reset(location = this.spec.location) {
    this.x = location[0];
    this.y = location[1];
    this.ori = location[2];
    this.vx = 0;
    this.vy = 0;
    this.rfx = 0;
    this.rfy = 0;
    this.ax = 0;
    this.ay = 0;
    this.friction = this.baseFriction;
  }

  applyActions(actions) {
    this.rfx = 0;
    this.rfy = 0;
    this.friction = this.baseFriction;

    if (actions[0]) {
      this.rfx += this.spec.pull * Math.cos(this.ori);
      this.rfy += this.spec.pull * Math.sin(this.ori);
    }
    if (actions[1]) {
      this.friction = this.spec.brakeMultiplier * this.baseFriction;
    }
    if (actions[2]) this.ori -= STEER_RATE;
    if (actions[3]) this.ori += STEER_RATE;
  }

  advance(fps, gravity) {
    this.ori %= 2 * Math.PI;

    const speed = Math.hypot(this.vx, this.vy);
    if (speed > 0) {
      this.rfx -= (this.spec.mass * gravity * this.friction * this.vx) / speed;
      this.rfy -= (this.spec.mass * gravity * this.friction * this.vy) / speed;
    }

    this.ax = this.rfx / this.spec.mass / fps;
    this.ay = this.rfy / this.spec.mass / fps;
    this.vx += this.ax;
    this.vy += this.ay;
    this.x += this.vx / fps;
    this.y += this.vy / fps;
  }

  cornerPoints() {
    return rotatedCorners(this.x, this.y, this.ori, this.spec.length, this.spec.width);
  }

  edges() {
    return cornerSegments(this.cornerPoints());
  }

  intersects(segments) {
    const edges = this.edges();
    for (let e = 0; e < edges.length; e += 1) {
      for (let s = 0; s < segments.length; s += 1) {
        if (edges[e].intersects(segments[s])) return true;
      }
    }
    return false;
  }
}

export class Simulation {
  constructor(
    level,
    {
      carSpec = DEFAULT_CAR,
      config = {},
      rewardStrategy = calcRewardStage1,
    } = {},
  ) {
    this.level = level;
    this.config = { ...DEFAULT_SIM_CONFIG, ...config };
    this.car = new Car(carSpec);
    this.rewardStrategy = rewardStrategy;
    this.rays = { front: [], motion: [] };
    this.lastObservation = null;
    this.reset();
  }

  reset() {
    this.car.reset(this.level.location);
    this.checkNumber = 0;
    this.steps = 0;
    this.score = 0;
    this.running = true;
    this.chosenWalls = this.level.walls.slice();
    const [normalised] = this.sense();
    this.lastObservation = this.observation(normalised);
    return this.lastObservation;
  }

  sense() {
    const origin = [this.car.x, this.car.y];
    const walls = this.level.walls;
    const front = castRays(
      origin,
      this.car.ori,
      this.config.rayCount,
      walls,
      this.config.rayRange,
    );
    const motionDirection = Math.atan2(this.car.vy, this.car.vx);
    const motion = castRays(
      origin,
      motionDirection,
      this.config.rayCount,
      walls,
      this.config.rayRange,
    );
    this.rays = { front, motion };
    const raw = front.concat(motion);
    const normalised = raw.map((distance) => clamp(distance / this.config.rayRange));
    return [normalised, raw];
  }

  observation(normalisedRays) {
    const spec = this.car.spec;
    return [
      clamp(spec.mass / MAX_CAR_MASS),
      clamp(spec.length / MAX_CAR_LENGTH),
      clamp(spec.width / MAX_CAR_WIDTH),
      clamp(this.car.friction / MAX_CAR_FRICTION),
      clamp(spec.brakeMultiplier / MAX_CAR_BRAKE_MULTIPLIER),
      clamp(spec.pull / MAX_CAR_PULL),
      (Math.sin(this.car.ori) + 1) / 2,
      (Math.cos(this.car.ori) + 1) / 2,
      (this.car.vx / MAX_CAR_VX + 1) / 2,
      (this.car.vy / MAX_CAR_VY + 1) / 2,
      ...normalisedRays,
    ];
  }

  // The observation matching the current physical state. Cached so recording
  // and policies do not have to ray-cast twice per frame.
  observe() {
    if (this.lastObservation === null) {
      const [normalised] = this.sense();
      this.lastObservation = this.observation(normalised);
    }
    return this.lastObservation;
  }

  step(actions) {
    this.car.applyActions(actions);
    this.car.advance(this.level.fps, this.level.gravity);

    if (this.config.useQuadrant) {
      const active = quadrantFlags(
        this.car.x,
        this.car.y,
        this.level.proportions[0],
        this.level.proportions[1],
      );
      for (const [x, y] of this.car.cornerPoints()) {
        const flags = quadrantFlags(x, y, this.level.proportions[0], this.level.proportions[1]);
        for (let q = 0; q < 4; q += 1) if (flags[q]) active[q] = true;
      }
      this.chosenWalls = selectByQuadrants(
        this.level.walls,
        this.level.wallQuadrants,
        active,
      );
    } else {
      this.chosenWalls = this.level.walls.slice();
    }

    const [normalisedRays, rawRays] = this.sense();
    const minWallDistance = Math.min(...rawRays);
    const velocityScalar = Math.hypot(this.car.vx, this.car.vy);

    const crashed = this.car.intersects(this.chosenWalls);
    if (crashed) this.running = false;

    let checkpointActivated = false;
    if (this.level.checkpoints.length > 0) {
      const gate = this.level.checkpoints[this.checkNumber];
      if (gate.turned && this.car.intersects([gate])) {
        checkpointActivated = true;
        this.score += 1;
        this.checkNumber = (this.checkNumber + 1) % this.level.checkpoints.length;
      }
    }

    const reward = this.rewardStrategy({
      minWallDistance,
      velocityScalar,
      crashed,
      checkpointActivated,
    });

    this.steps += 1;
    const truncated = this.config.maxSteps > 0 && this.steps >= this.config.maxSteps;
    this.lastObservation = this.observation(normalisedRays);

    return {
      observation: this.lastObservation,
      reward,
      terminated: crashed,
      truncated,
      info: {
        score: this.score,
        steps: this.steps,
        checkpoint: this.checkNumber,
        velocity: velocityScalar,
        minWallDistance,
        crashed,
        checkpointActivated,
      },
    };
  }
}
