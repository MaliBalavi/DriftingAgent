// Tiny dependency-free line chart used by the GA and imitation panels.

function formatValue(value) {
  const magnitude = Math.abs(value);
  if (magnitude >= 1000) return value.toFixed(0);
  if (magnitude >= 100) return value.toFixed(1);
  return value.toFixed(2);
}

export function drawChart(canvas, data, series) {
  const context = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);
  context.fillStyle = '#060c12';
  context.fillRect(0, 0, width, height);

  const padding = { left: 46, right: 12, top: 24, bottom: 22 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  context.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  context.textBaseline = 'middle';

  if (!data.length) {
    context.fillStyle = '#526577';
    context.textAlign = 'center';
    context.fillText('waiting for data…', width / 2, height / 2);
    return;
  }

  let minimum = Infinity;
  let maximum = -Infinity;
  for (const point of data) {
    for (const item of series) {
      const value = point[item.key];
      if (Number.isFinite(value)) {
        minimum = Math.min(minimum, value);
        maximum = Math.max(maximum, value);
      }
    }
  }
  if (!Number.isFinite(minimum) || !Number.isFinite(maximum)) return;
  if (minimum === maximum) {
    minimum -= 1;
    maximum += 1;
  }
  const span = maximum - minimum;
  minimum -= span * 0.08;
  maximum += span * 0.08;

  const xFor = (index) =>
    data.length === 1
      ? padding.left + plotWidth / 2
      : padding.left + (index / (data.length - 1)) * plotWidth;
  const yFor = (value) =>
    padding.top + (1 - (value - minimum) / (maximum - minimum)) * plotHeight;

  context.lineWidth = 1;
  context.textAlign = 'right';
  for (let tick = 0; tick <= 4; tick += 1) {
    const y = padding.top + (tick / 4) * plotHeight;
    context.strokeStyle = 'rgba(255, 255, 255, 0.06)';
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(width - padding.right, y);
    context.stroke();

    context.fillStyle = '#526577';
    context.fillText(formatValue(maximum - (tick / 4) * (maximum - minimum)), padding.left - 6, y);
  }

  for (const item of series) {
    context.strokeStyle = item.color;
    context.lineWidth = 2;
    context.beginPath();
    data.forEach((point, index) => {
      const x = xFor(index);
      const y = yFor(point[item.key]);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();

    const last = data[data.length - 1];
    context.fillStyle = item.color;
    context.beginPath();
    context.arc(xFor(data.length - 1), yFor(last[item.key]), 2.5, 0, Math.PI * 2);
    context.fill();
  }

  let legendX = padding.left;
  context.textAlign = 'left';
  for (const item of series) {
    context.fillStyle = item.color;
    context.fillRect(legendX, 8, 7, 7);
    context.fillStyle = '#8fa2b5';
    context.fillText(item.label, legendX + 11, 11.5);
    legendX += 20 + context.measureText(item.label).width;
  }

  context.fillStyle = '#526577';
  context.textAlign = 'left';
  context.fillText('1', padding.left, height - 10);
  context.textAlign = 'right';
  context.fillText(String(data.length), width - padding.right, height - 10);
}
