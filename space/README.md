---
title: chunkpoint
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
license: apache-2.0
models: [Hassan-touayouch/chunkpoint-small]
short_description: Split text into chunks in 10 languages
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Paste a text and see where chunkpoint-small cuts it. The model runs in the browser with ONNX
Runtime Web; `core.js` is a port of the cutting rules of the Python library.
