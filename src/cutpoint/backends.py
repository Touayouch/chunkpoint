"""Model runners: a batch of token id lists in, class probabilities per token out."""

from pathlib import Path

import numpy as np


def _pad(batch, pad_id):
    n = max(len(x) for x in batch)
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

    def __call__(self, batch, pad_id):
        ids, mask = _pad(batch, pad_id)
        feed = {"input_ids": ids, "attention_mask": mask}
        logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        probs = _softmax(logits.astype(np.float32))
        return [probs[i, : len(x)] for i, x in enumerate(batch)]


def export_onnx(path, out=None, quantize=True, opset=17):
    """Write <out>/onnx/model.onnx and, with quantize, the int8 model_int8.onnx.

    out defaults to the model directory.
    """
    import torch
    from transformers import AutoModelForTokenClassification

    out = Path(out or path) / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForTokenClassification.from_pretrained(path, attn_implementation="eager")
    model.eval()

    class Wrap(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    ids = torch.ones((2, 16), dtype=torch.long)
    mask = torch.ones((2, 16), dtype=torch.long)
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
    )
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(out / "model.onnx"), str(out / "model_int8.onnx"), weight_type=QuantType.QInt8
        )
    return out
