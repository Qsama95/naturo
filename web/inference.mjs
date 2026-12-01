export const INPUT_SIZE = 416;
export const DETECTION_THRESHOLD = 0.65;

export function packBgr(rgba, input) {
  const plane = rgba.length / 4;
  for (let i = 0, pixel = 0; pixel < plane; i += 4, pixel++) {
    input[pixel] = rgba[i + 2];
    input[plane + pixel] = rgba[i + 1];
    input[2 * plane + pixel] = rgba[i];
  }
  return input;
}

export function bestDetection(output, labelCount, scale, width, height, threshold = DETECTION_THRESHOLD) {
  const stride = 5 + labelCount;
  let best = null;
  for (let offset = 0; offset < output.length; offset += stride) {
    let bestLabel = 0;
    for (let label = 1; label < labelCount; label++) {
      if (output[offset + 5 + label] > output[offset + 5 + bestLabel]) bestLabel = label;
    }
    const score = output[offset + 4] * output[offset + 5 + bestLabel];
    if (score < threshold || (best && score <= best.score)) continue;
    const [x, y, w, h] = output.subarray(offset, offset + 4);
    const left = Math.max(0, (x - w / 2) / scale);
    const right = Math.min(width - 1, (x + w / 2) / scale);
    const top = Math.max(0, (y - h / 2) / scale);
    const bottom = Math.min(height - 1, (y + h / 2) / scale);
    if (right > left && bottom > top) best = { label: bestLabel, score, left, right, top, bottom };
  }
  return best;
}

export function* soundtrack(tracks, random = Math.random) {
  const [opener, ...rest] = tracks;
  while (true) {
    yield opener;
    const shuffled = rest.slice();
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    yield* shuffled;
  }
}
