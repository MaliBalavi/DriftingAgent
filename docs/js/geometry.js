// 2D geometry used by the browser simulator. This is a faithful port of
// src/drifting_agent/geometry.py (same segment/ray math, same results).

const EPSILON = 1e-12;

export function clamp(value, low = 0, high = 1) {
  return Math.max(low, Math.min(high, value));
}

export function bboxesOverlap(a, b) {
  return !(a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]);
}

export class Segment {
  constructor(x1, y1, x2, y2, turned = true) {
    if (x1 === x2 && y1 === y2) {
      throw new Error('A segment must have two distinct endpoints.');
    }
    this.x1 = x1;
    this.y1 = y1;
    this.x2 = x2;
    this.y2 = y2;
    this.turned = turned;
  }

  get bounds() {
    return [
      Math.min(this.x1, this.x2),
      Math.min(this.y1, this.y2),
      Math.max(this.x1, this.x2),
      Math.max(this.y1, this.y2),
    ];
  }

  get start() {
    return [this.x1, this.y1];
  }

  get end() {
    return [this.x2, this.y2];
  }

  intersectionParameters(other) {
    const rx = this.x2 - this.x1;
    const ry = this.y2 - this.y1;
    const sx = other.x2 - other.x1;
    const sy = other.y2 - other.y1;
    const denominator = rx * sy - ry * sx;
    if (Math.abs(denominator) < EPSILON) return null;

    const qpx = other.x1 - this.x1;
    const qpy = other.y1 - this.y1;
    const t = (qpx * sy - qpy * sx) / denominator;
    const u = (qpx * ry - qpy * rx) / denominator;
    if (t >= 0 && t <= 1 && u >= 0 && u <= 1) return [t, u];
    return null;
  }

  // Allocation-free boolean test used in the collision hot path.
  intersects(other) {
    const rx = this.x2 - this.x1;
    const ry = this.y2 - this.y1;
    const sx = other.x2 - other.x1;
    const sy = other.y2 - other.y1;
    const denominator = rx * sy - ry * sx;
    if (Math.abs(denominator) < EPSILON) return false;

    const qpx = other.x1 - this.x1;
    const qpy = other.y1 - this.y1;
    const t = (qpx * sy - qpy * sx) / denominator;
    const u = (qpx * ry - qpy * rx) / denominator;
    return t >= 0 && t <= 1 && u >= 0 && u <= 1;
  }

  intersectionPoint(other) {
    const params = this.intersectionParameters(other);
    if (params === null) return null;
    const t = params[0];
    return [this.x1 + t * (this.x2 - this.x1), this.y1 + t * (this.y2 - this.y1)];
  }
}

export function castRay(origin, angle, maxDistance, segments, { skipUnturned = false } = {}) {
  const x = origin[0];
  const y = origin[1];
  const endX = x + maxDistance * Math.cos(angle);
  const endY = y + maxDistance * Math.sin(angle);
  const rayBounds = [Math.min(x, endX), Math.min(y, endY), Math.max(x, endX), Math.max(y, endY)];

  let best = maxDistance;
  let bestSq = best * best;
  const rx = endX - x;
  const ry = endY - y;

  for (let index = 0; index < segments.length; index += 1) {
    const segment = segments[index];
    if (skipUnturned && !segment.turned) continue;
    if (!bboxesOverlap(rayBounds, segment.bounds)) continue;

    const sx = segment.x2 - segment.x1;
    const sy = segment.y2 - segment.y1;
    const denominator = rx * sy - ry * sx;
    if (Math.abs(denominator) < EPSILON) continue;

    const qpx = segment.x1 - x;
    const qpy = segment.y1 - y;
    const t = (qpx * sy - qpy * sx) / denominator;
    const u = (qpx * ry - qpy * rx) / denominator;
    if (!(t >= 0 && t <= 1 && u >= 0 && u <= 1)) continue;

    const distanceSq = (t * maxDistance) ** 2;
    if (distanceSq < bestSq) {
      bestSq = distanceSq;
      best = t * maxDistance;
    }
  }

  return best;
}

export function castRays(
  origin,
  orientation,
  count,
  segments,
  maxDistance,
  { fieldOfView = Math.PI, skipUnturned = false } = {},
) {
  if (count < 1) return [];
  const step = count > 1 ? fieldOfView / (count - 1) : 0;
  const start = count === 1 ? orientation : orientation - fieldOfView / 2;
  const distances = [];
  for (let index = 0; index < count; index += 1) {
    distances.push(
      castRay(origin, start + index * step, maxDistance, segments, { skipUnturned }),
    );
  }
  return distances;
}

export function rotatedCorners(x, y, orientation, length, width) {
  const cosO = Math.cos(orientation);
  const sinO = Math.sin(orientation);
  const halfLength = length / 2;
  const halfWidth = width / 2;
  const local = [
    [-halfLength, -halfWidth],
    [halfLength, -halfWidth],
    [halfLength, halfWidth],
    [-halfLength, halfWidth],
  ];
  return local.map(([lx, ly]) => [
    x + lx * cosO - ly * sinO,
    y + lx * sinO + ly * cosO,
  ]);
}

export function cornerSegments(corners) {
  const segments = [];
  for (let index = 0; index < corners.length; index += 1) {
    const current = corners[index];
    const next = corners[(index + 1) % corners.length];
    segments.push(new Segment(current[0], current[1], next[0], next[1]));
  }
  return segments;
}

export function quadrantFlags(x, y, width, height) {
  return [
    x < width / 2 && y < height / 2,
    x >= width / 2 && y < height / 2,
    x < width / 2 && y >= height / 2,
    x >= width / 2 && y >= height / 2,
  ];
}

export function selectByQuadrants(segments, segmentQuadrants, activeQuadrants) {
  const result = [];
  for (let index = 0; index < segments.length; index += 1) {
    const flags = segmentQuadrants[index];
    let keep = false;
    for (let q = 0; q < 4; q += 1) {
      if (flags[q] && activeQuadrants[q]) {
        keep = true;
        break;
      }
    }
    if (keep) result.push(segments[index]);
  }
  return result;
}
