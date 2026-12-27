// Port of src/chunkpoint/core.py and of the chunk building in splitter.py.

// Half of the library window: 4096 tokens need more memory than WebAssembly can address.
export const WINDOW = 2048;
export const STRIDE = 1024;
export const THRESHOLD = 0.8;
const RADIUS = 3;

export function windowStarts(n, size, stride) {
  if (n <= size) return [0];
  const starts = [];
  for (let s = 0; s <= n - size; s += stride) starts.push(s);
  if (starts.at(-1) + size < n) starts.push(n - size);
  return starts;
}

// End position in the text of each token. The tokenizer writes spaces as U+2581, may add one
// at the start, and writes unknown characters as UTF-8 bytes like <0xE2>.
export function tokenEnds(text, tokens) {
  const plain = text.replaceAll(" ", "\u2581");
  const ends = [];
  let pos = 0;
  let bytes = 0;
  for (const token of tokens) {
    if (plain.startsWith(token, pos)) {
      pos += token.length;
    } else if (/^<0x[0-9A-F]{2}>$/.test(token)) {
      const char = String.fromCodePoint(text.codePointAt(pos));
      bytes += 1;
      if (bytes === new TextEncoder().encode(char).length) {
        pos += char.length;
        bytes = 0;
      } else {
        ends.push(pos + char.length);
        continue;
      }
    } else if (token[0] === "\u2581" && plain.startsWith(token.slice(1), pos)) {
      pos += token.length - 1;
      if (pos === 0) {
        ends.push(String.fromCodePoint(text.codePointAt(0)).length);
        continue;
      }
    } else {
      throw new Error(`token ${JSON.stringify(token)} not found at ${pos}`);
    }
    ends.push(pos);
  }
  return ends;
}

const isAlnum = (c) => /^[\p{L}\p{N}]$/u.test(c);
const isCjk = (c) =>
  (c >= "\u3040" && c <= "\u9fff") ||
  (c >= "\uf900" && c <= "\ufaff") ||
  (c >= "\uff00" && c <= "\uffef");

function wordEnds(text, ends) {
  return ends.map((e) => {
    if (e <= 0 || e >= text.length) return true;
    const low = text.charCodeAt(e - 1);
    const a = low >= 0xdc00 && low <= 0xdfff ? text.slice(e - 2, e) : text[e - 1];
    const b = String.fromCodePoint(text.codePointAt(e));
    return !(isAlnum(a) && isAlnum(b)) || isCjk(a) || isCjk(b);
  });
}

function peaks(score, threshold) {
  const order = [...score.keys()]
    .filter((i) => score[i] >= threshold)
    .sort((i, j) => score[j] - score[i] || i - j);
  const taken = new Set();
  for (const i of order) {
    let free = true;
    for (let j = i - RADIUS; j <= i + RADIUS; j++) if (taken.has(j)) free = false;
    if (free) taken.add(i);
  }
  return [...taken].sort((a, b) => a - b);
}

function splitLong(start, end, score, maxTokens, minTokens, ok) {
  const todo = [[start, end]];
  const done = [];
  while (todo.length) {
    const [a, b] = todo.pop();
    if (b - a <= maxTokens) {
      done.push([a, b]);
      continue;
    }
    const m = Math.max(minTokens, 1);
    let lo = a + m - 1;
    let hi = b - m - 1;
    if (lo > hi) [lo, hi] = [a, b - 2];
    let best = -1;
    let any = lo;
    for (let i = lo; i <= hi; i++) {
      if (score[i] > score[any]) any = i;
      if (ok[i] && (best < 0 || score[i] > score[best])) best = i;
    }
    const cut = (best < 0 ? any : best) + 1;
    todo.push([cut, b], [a, cut]);
  }
  return done.sort((x, y) => x[0] - y[0]);
}

function mergeSmall(segs, score, maxTokens, minTokens) {
  const stuck = new Set();
  const size = (s) => s[1] - s[0];
  while (segs.length > 1) {
    let k = -1;
    segs.forEach((s, i) => {
      if (size(s) < minTokens && !stuck.has(s) && (k < 0 || size(s) < size(segs[k]))) k = i;
    });
    if (k < 0) break;
    const options = [];
    if (k > 0) options.push([score[segs[k][0] - 1], k - 1]);
    if (k + 1 < segs.length) options.push([score[segs[k][1] - 1], k + 1]);
    options.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    const found = options.find(([, j]) => size(segs[j]) + size(segs[k]) <= maxTokens);
    if (found) {
      const lo = Math.min(found[1], k);
      segs.splice(lo, 2, [segs[lo][0], segs[lo + 1][1]]);
    } else {
      stuck.add(segs[k]);
    }
  }
  return segs;
}

// probs: flat [none, paragraph, section] per token. Returns [{text, tokens}].
export function buildChunks(text, ends, probs, { maxTokens, minTokens, level }) {
  const n = ends.length;
  if (!n) return [];
  const score = Float32Array.from({ length: n }, (_, i) => 1 - probs[3 * i]);
  const cuts = peaks(score, THRESHOLD).filter(
    (i) => i < n - 1 && (level !== "section" || probs[3 * i + 2] > probs[3 * i + 1]),
  );
  const ok = wordEnds(text, ends);
  const bounds = [0, ...cuts.map((i) => i + 1), n];
  let segs = bounds
    .slice(1)
    .flatMap((b, i) => splitLong(bounds[i], b, score, maxTokens, minTokens, ok));
  segs = mergeSmall(segs, score, maxTokens, minTokens);
  const chunks = [];
  let start = 0;
  segs.forEach(([a, b], k) => {
    const end = k === segs.length - 1 ? text.length : ends[b - 1];
    const body = text.slice(start, end).trim();
    if (body) chunks.push({ text: body, tokens: b - a });
    start = end;
  });
  return chunks;
}

// Token end positions and probabilities of a text. run(ids) returns flat logits.
export async function predict(text, tokenizer, run, onWindow = () => {}) {
  const { ids, tokens } = tokenizer.encode(text, { add_special_tokens: false });
  const n = ids.length;
  const probs = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) probs[3 * i] = 1;
  const size = WINDOW - 2;
  const starts = n ? windowStarts(n, size, STRIDE) : [];
  for (const [w, start] of starts.entries()) {
    onWindow(w + 1, starts.length);
    const part = ids.slice(start, start + size);
    const logits = await run(part);
    for (let i = 0; i < part.length; i++) {
      const x = logits.subarray(3 * (i + 1), 3 * (i + 2));
      const top = Math.max(...x);
      const e = [Math.exp(x[0] - top), Math.exp(x[1] - top), Math.exp(x[2] - top)];
      const sum = e[0] + e[1] + e[2];
      const at = 3 * (start + i);
      if (e[0] / sum < probs[at]) for (let c = 0; c < 3; c++) probs[at + c] = e[c] / sum;
    }
  }
  return { ends: tokenEnds(text, tokens), probs };
}

// Input arrays for the model: bos and eos added, padded to a multiple of 64.
export function modelInput(ids, bos, eos, pad) {
  const used = ids.length + 2;
  const length = Math.ceil(used / 64) * 64;
  const input = new BigInt64Array(length).fill(BigInt(pad));
  const mask = new BigInt64Array(length).fill(1n, 0, used);
  input[0] = BigInt(bos);
  ids.forEach((id, i) => (input[i + 1] = BigInt(id)));
  input[used - 1] = BigInt(eos);
  return { input, mask, length };
}
