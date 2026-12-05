// Canvas renderer for the track, gates, sensor rays and car.

import { clamp, rotatedCorners } from './geometry.js';

export function createRenderer(canvas) {
  const context = canvas.getContext('2d');

  function applyCamera(level, sim, camera) {
    const width = canvas.width;
    const height = canvas.height;
    if (camera === 'follow' && sim) {
      const scale = 2.2;
      let offsetX = sim.car.x * scale - width / 2;
      let offsetY = sim.car.y * scale - height / 2;
      offsetX = clamp(offsetX, 0, Math.max(0, level.proportions[0] * scale - width));
      offsetY = clamp(offsetY, 0, Math.max(0, level.proportions[1] * scale - height));
      context.setTransform(scale, 0, 0, scale, -offsetX, -offsetY);
      return scale;
    }
    const scaleX = width / level.proportions[0];
    const scaleY = height / level.proportions[1];
    context.setTransform(scaleX, 0, 0, scaleY, 0, 0);
    return Math.min(scaleX, scaleY);
  }

  function drawGrid(level, scale) {
    const [width, height] = level.proportions;
    context.strokeStyle = 'rgba(120, 180, 220, 0.045)';
    context.lineWidth = 1 / scale;
    context.beginPath();
    for (let x = 0; x <= width; x += 100) {
      context.moveTo(x, 0);
      context.lineTo(x, height);
    }
    for (let y = 0; y <= height; y += 100) {
      context.moveTo(0, y);
      context.lineTo(width, y);
    }
    context.stroke();
  }

  function drawWalls(level, sim, scale) {
    context.lineCap = 'round';
    context.strokeStyle = 'rgba(34, 211, 238, 0.32)';
    context.lineWidth = 3.4 / scale;
    context.beginPath();
    for (const wall of level.walls) {
      context.moveTo(wall.x1, wall.y1);
      context.lineTo(wall.x2, wall.y2);
    }
    context.stroke();

    if (sim) {
      context.strokeStyle = 'rgba(94, 234, 255, 0.92)';
      context.lineWidth = 4.6 / scale;
      context.beginPath();
      for (const wall of sim.chosenWalls) {
        context.moveTo(wall.x1, wall.y1);
        context.lineTo(wall.x2, wall.y2);
      }
      context.stroke();
    }
  }

  function drawGates(level, sim, scale) {
    const activeIndex = sim
      ? sim.checkNumber % Math.max(1, level.checkpoints.length)
      : 0;
    const pulse = 0.72 + 0.28 * Math.sin(performance.now() / 280);

    level.checkpoints.forEach((gate, index) => {
      const active = index === activeIndex;
      context.strokeStyle = active
        ? `rgba(255, 64, 200, ${pulse})`
        : 'rgba(167, 139, 250, 0.2)';
      context.lineWidth = (active ? 6.5 : 2) / scale;
      context.beginPath();
      context.moveTo(gate.x1, gate.y1);
      context.lineTo(gate.x2, gate.y2);
      context.stroke();

      if (active) {
        const midX = (gate.x1 + gate.x2) / 2;
        const midY = (gate.y1 + gate.y2) / 2;
        context.fillStyle = 'rgba(255, 64, 200, 0.85)';
        context.beginPath();
        context.arc(midX, midY, 8, 0, Math.PI * 2);
        context.fill();
      }
    });

    if (sim && level.checkpoints.length > 0) {
      const gate = level.checkpoints[sim.checkNumber % level.checkpoints.length];
      const midX = (gate.x1 + gate.x2) / 2;
      const midY = (gate.y1 + gate.y2) / 2;
      context.save();
      context.setLineDash([9 / scale, 9 / scale]);
      context.strokeStyle = 'rgba(255, 64, 200, 0.16)';
      context.lineWidth = 1.5 / scale;
      context.beginPath();
      context.moveTo(sim.car.x, sim.car.y);
      context.lineTo(midX, midY);
      context.stroke();
      context.restore();
    }
  }

  function drawRays(sim, scale) {
    const car = sim.car;
    const originX = car.x;
    const originY = car.y;

    const drawFan = (distances, baseAngle, color) => {
      if (!distances.length) return;
      const count = distances.length;
      const step = count > 1 ? Math.PI / (count - 1) : 0;
      const start = count > 1 ? baseAngle - Math.PI / 2 : baseAngle;
      context.strokeStyle = color;
      context.lineWidth = 1.2 / scale;
      context.beginPath();
      distances.forEach((distance, index) => {
        const angle = start + index * step;
        context.moveTo(originX, originY);
        context.lineTo(originX + distance * Math.cos(angle), originY + distance * Math.sin(angle));
      });
      context.stroke();
    };

    drawFan(sim.rays.front, car.ori, 'rgba(34, 211, 238, 0.3)');
    drawFan(sim.rays.motion, Math.atan2(car.vy, car.vx), 'rgba(251, 191, 36, 0.24)');
  }

  function drawCar(car, scale) {
    const corners = rotatedCorners(
      car.x,
      car.y,
      car.ori,
      car.spec.length,
      car.spec.width,
    );

    context.fillStyle = `rgb(${car.spec.color.join(',')})`;
    context.strokeStyle = 'rgba(235, 250, 255, 0.95)';
    context.lineWidth = 1.6 / scale;
    context.beginPath();
    context.moveTo(corners[0][0], corners[0][1]);
    for (let index = 1; index < corners.length; index += 1) {
      context.lineTo(corners[index][0], corners[index][1]);
    }
    context.closePath();
    context.fill();
    context.stroke();

    const halfWidth = car.spec.width / 2;
    const halfLength = car.spec.length / 2;
    const cos = Math.cos(car.ori);
    const sin = Math.sin(car.ori);
    const noseX = car.x + halfLength * 0.82 * cos;
    const noseY = car.y + halfLength * 0.82 * sin;
    const baseX = car.x + halfLength * 0.3 * cos;
    const baseY = car.y + halfLength * 0.3 * sin;
    const sideX = halfWidth * 0.42 * -sin;
    const sideY = halfWidth * 0.42 * cos;
    const triangle = [
      [noseX, noseY],
      [baseX + sideX, baseY + sideY],
      [baseX - sideX, baseY - sideY],
    ];

    context.fillStyle = '#ff3b5c';
    context.beginPath();
    context.moveTo(triangle[0][0], triangle[0][1]);
    context.lineTo(triangle[1][0], triangle[1][1]);
    context.lineTo(triangle[2][0], triangle[2][1]);
    context.closePath();
    context.fill();
  }

  return function render({ level, sim, camera = 'fit', showRays = false }) {
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.fillStyle = '#04070b';
    context.fillRect(0, 0, canvas.width, canvas.height);

    if (!level) return;
    const scale = applyCamera(level, sim, camera);
    drawGrid(level, scale);
    drawWalls(level, sim, scale);
    drawGates(level, sim, scale);
    if (showRays && sim) drawRays(sim, scale);
    if (sim) drawCar(sim.car, scale);
  };
}
