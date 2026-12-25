"""Model runners: a batch of token id lists in, class probabilities per token out."""

import json
from pathlib import Path

import numpy as np


def _pad(batch, pad_id, multiple=1):
    n = max(len(x) for x in batch)
    n += -n % multiple
    ids = np.full((len(batch), n), pad_id, dtype=np.int64)
    mask = np.zeros((len(batch), n), dtype=np.int64)
    for i, x in enumerate(batch):
        ids[i, : len(x)] = x
        mask[i, : len(x)] = 1
    return ids, mask


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


class TorchBackend:
    def __init__(self, path, device=None, dtype=None):
        import torch
        from transformers import AutoModelForTokenClassification

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        model = AutoModelForTokenClassification.from_pretrained(path, dtype=dtype)
        self.model = model.eval().to(device)
        self.device = device

    def __call__(self, batch, pad_id):
        ids, mask = _pad(batch, pad_id)
        with self.torch.inference_mode():
            ids = self.torch.from_numpy(ids).to(self.device)
            mask = self.torch.from_numpy(mask).to(self.device)
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            probs = logits.float().softmax(-1).cpu().numpy()
        return [probs[i, : len(x)] for i, x in enumerate(batch)]


class OnnxBackend:
    def __init__(self, path, file=None, threads=None):
        import onnxruntime as ort

        path = Path(path)
        if file is None:
            file = next(
                (f for f in ("model_int8.onnx", "model.onnx") if (path / "onnx" / f).exists()),
                "model.onnx",
            )
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path / "onnx" / file), opts, providers=providers)
        self.inputs = {i.name for i in self.session.get_inputs()}
        config = json.loads((path / "config.json").read_text())
        self.multiple = config.get("local_attention", 128) // 2

    def __call__(self, batch, pad_id):
        ids, mask = _pad(batch, pad_id, self.multiple)
        feed = {"input_ids": ids, "attention_mask": mask}
        logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        probs = _softmax(logits.astype(np.float32))
        return [probs[i, : len(x)] for i, x in enumerate(batch)]


NEG = -1e9


def _blocks(x, size, fill):
    """[b, h, n, ...] -> [b, h, n // size, 3 * size, ...]: each block with its two neighbours."""
    import torch

    x = x.reshape(x.shape[0], x.shape[1], -1, size, *x.shape[3:])
    edge = torch.full_like(x[:, :, :1], fill)
    return torch.cat([torch.cat([edge, x[:, :, :-1]], 2), x, torch.cat([x[:, :, 1:], edge], 2)], 3)


def _global_attention(q, k, v, bias, h, scale):
    """Full attention as one onnxruntime operator, which works in cache-sized blocks.

    That operator is slower with a mask input, so the key bias goes in an extra dimension:
    1 in every query, the bias in the keys.
    """
    import torch

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, heads, scale):
            return v.clone()

        @staticmethod
        def symbolic(g, q, k, v, heads, scale):
            name = "com.microsoft::MultiHeadAttention"
            return g.op(name, q, k, v, num_heads_i=heads, scale_f=scale).setType(v.type())

    b, _, _, d = q.shape
    k = torch.cat([k, bias.transpose(2, 3).expand(-1, h, -1, -1)], -1)
    q = torch.cat([q, torch.ones_like(q[..., :1])], -1)
    q, k, v = (x.transpose(1, 2).flatten(2) for x in (q, k, v))
    return Attention.apply(q, k, v, h, scale).reshape(b, -1, h, d)


def _export_attention(module, query, key, value, attention_mask, scaling, **kwargs):
    """Attention for export. attention_mask is an additive key bias [b, 1, 1, n].

    Sliding window layers use blocks of `half window` tokens that see their two neighbour
    blocks, so cost grows linearly with length. n must be a multiple of the half window.
    """
    import torch

    if kwargs.get("sliding_window") is None:
        heads = module.config.num_attention_heads
        return _global_attention(query, key, value, attention_mask, heads, scaling), None
    size = module.config.sliding_window
    b, h, _, d = query.shape
    q = query.reshape(b, h, -1, size, d)
    k = _blocks(key, size, 0.0)
    v = _blocks(value, size, 0.0)
    bias = _blocks(attention_mask.reshape(b, 1, -1, 1), size, NEG).transpose(-1, -2)
    i = torch.arange(size)[:, None]
    j = torch.arange(3 * size)[None, :] - size
    near = torch.where((i - j).abs() <= size, 0.0, NEG)
    w = torch.matmul(q, k.transpose(-1, -2)) * scaling + bias + near
    out = torch.matmul(w.softmax(-1), v).reshape(b, h, -1, d)
    return out.transpose(1, 2), None


def quantize_onnx(src, dst):
    """Dynamic int8. Weights use 7 bits: with 8, sums overflow on CPUs without VNNI.

    The output layer of each MLP stays in fp32, quantizing it costs 2 to 3 points of F1.
    """
    import tempfile

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    graph = onnx.load(str(src), load_external_data=False).graph
    keep = [n.name for n in graph.node if n.op_type == "MatMul" and "/mlp/Wo/" in n.name]
    with tempfile.TemporaryDirectory() as tmp:
        linear = str(Path(tmp) / "linear.onnx")
        quantize_dynamic(
            str(src),
            linear,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=keep,
            per_channel=True,
            reduce_range=True,
        )
        quantize_dynamic(
            linear, str(dst), weight_type=QuantType.QUInt8, op_types_to_quantize=["Gather"]
        )


def export_onnx(path, out=None, quantize=True, opset=17):
    """Write <out>/onnx/model.onnx and, with quantize, the int8 model_int8.onnx.

    out defaults to the model directory. The graph takes inputs whose length is a
    multiple of half the local attention window.
    """
    import torch
    from transformers import AttentionInterface, AutoModelForTokenClassification

    out = Path(out or path) / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    AttentionInterface.register("chunkpoint_export", _export_attention)
    model = AutoModelForTokenClassification.from_pretrained(
        path, attn_implementation="chunkpoint_export"
    )
    model.eval()

    class Wrap(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            bias = (1.0 - attention_mask[:, None, None, :].float()) * NEG
            masks = {"full_attention": bias, "sliding_attention": bias}
            return self.model(input_ids=input_ids, attention_mask=masks).logits

    n = 4 * model.config.sliding_window
    ids = torch.ones((2, n), dtype=torch.long)
    mask = torch.ones((2, n), dtype=torch.long)
    mask[1, n // 2 + 3 :] = 0
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(
        Wrap(model),
        (ids, mask),
        str(out / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": axes},
        opset_version=opset,
        dynamo=False,
        custom_opsets={"com.microsoft": 1},
    )
    if quantize:
        quantize_onnx(out / "model.onnx", out / "model_int8.onnx")
    return out
