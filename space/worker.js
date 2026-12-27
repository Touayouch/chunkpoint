// Loads the model and runs it away from the page, so the page stays responsive.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { Tokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.3.0/dist/tokenizers.min.mjs";
import { buildChunks, modelInput, predict } from "./core.js";

const REVISION = "880590692ef1e09e4deb749bc05fb1fd33ae12a5";
const BASE = `https://huggingface.co/Hassan-touayouch/chunkpoint-small/resolve/${REVISION}/`;
const FILES = {
  "tokenizer_config.json": 573,
  "tokenizer.json": 34363188,
  "onnx/model_int8.onnx": 172494775,
};
const CACHE = "chunkpoint-small";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, Math.max(1, Math.floor(navigator.hardwareConcurrency / 2)))
  : 1;

const total = Object.values(FILES).reduce((a, b) => a + b, 0);
let received = 0;
let ready;
let last = {};

async function openCache() {
  try {
    const cache = await caches.open(CACHE);
    for (const request of await cache.keys()) {
      if (!request.url.startsWith(BASE)) await cache.delete(request);
    }
    return cache;
  } catch {
    return null;
  }
}

async function download(cache, name) {
  const url = BASE + name;
  const saved = await cache?.match(url);
  if (saved) {
    received += FILES[name];
    postMessage({ type: "progress", received, total });
    return new Uint8Array(await saved.arrayBuffer());
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not download ${name} (${response.status})`);
  const out = new Uint8Array(FILES[name]);
  let at = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, at);
    at += value.length;
    received += value.length;
    postMessage({ type: "progress", received, total });
  }
  if (at !== out.length) throw new Error(`Download of ${name} was cut short`);
  await cache?.put(url, new Response(out)).catch(() => {});
  return out;
}

async function load() {
  const cache = await openCache();
  const files = await Promise.all(Object.keys(FILES).map((name) => download(cache, name)));
  postMessage({ type: "starting" });
  const [config, vocab] = files.map((f, i) => (i < 2 ? JSON.parse(new TextDecoder().decode(f)) : f));
  const tokenizer = new Tokenizer(vocab, config);
  const session = await ort.InferenceSession.create(files[2], { executionProviders: ["wasm"] });
  const id = (token) => tokenizer.token_to_id(token);
  const [bos, eos, pad] = [config.bos_token, config.eos_token, config.pad_token].map(id);
  const run = async (ids) => {
    const { input, mask, length } = modelInput(ids, bos, eos, pad);
    const tensor = (data) => new ort.Tensor("int64", data, [1, length]);
    const result = await session.run({ input_ids: tensor(input), attention_mask: tensor(mask) });
    return result[session.outputNames[0]].data;
  };
  return { tokenizer, run };
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      ready ??= load();
      const { tokenizer, run } = await ready;
      const started = performance.now();
      const cached = last.text === data.text;
      if (!cached) {
        const onWindow = (part, parts) => postMessage({ type: "running", part, parts });
        last = { text: data.text, ...(await predict(data.text, tokenizer, run, onWindow)) };
      }
      const chunks = buildChunks(data.text, last.ends, last.probs, data.options);
      const seconds = cached ? null : (performance.now() - started) / 1000;
      postMessage({ type: "chunks", chunks, tokens: last.ends.length, seconds });
    } catch (error) {
      if (!last.text) [ready, received] = [undefined, 0];
      postMessage({ type: "error", message: String(error.message ?? error) });
    }
  });
};
