"""Train a break classifier.

    python -m train.train train/configs/small-1024.yaml
    accelerate launch --multi_gpu --num_processes 2 -m train.train train/configs/small-1024.yaml

Any config key can be overridden: --set lr=1e-4 --set steps=200
Training resumes from <output_dir>/last when it exists. With time_limit (minutes), it saves
and stops before the limit, so a later session can resume.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from data.labels import IGNORE
from train.data import Collator
from train.metrics import BreakScorer

LABELS = ["none", "paragraph", "section"]


def load_config(path, overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    return cfg


def load_split(cfg, split):
    src = cfg["data"]
    if Path(src).exists():
        files = sorted(str(p) for p in Path(src, split).glob("*.parquet"))
        ds = load_dataset("parquet", data_files=files, split="train")
    else:
        ds = load_dataset(src, split="validation" if split == "val" else split)
    if cfg.get("langs"):
        langs = set(cfg["langs"])
        ds = ds.filter(lambda r: r["lang"] in langs)
    limit = cfg.get(f"max_{split}")
    if limit:
        ds = ds.shuffle(seed=cfg["seed"]).select(range(min(limit, len(ds))))
    return ds


def break_loss(logits, labels, weights, gamma):
    """Weighted cross entropy, with an optional focal term."""
    logits = logits.float().view(-1, logits.size(-1))
    labels = labels.view(-1)
    mask = labels != IGNORE
    logits, labels = logits[mask], labels[mask]
    loss = F.cross_entropy(logits, labels, weight=weights, reduction="none")
    if gamma:
        p = logits.softmax(-1).gather(1, labels[:, None]).squeeze(1)
        loss = loss * (1 - p).pow(gamma)
    return loss.sum() / max(len(labels), 1)


@torch.no_grad()
def evaluate(model, loader, acc, cfg, weights):
    model.eval()
    scorer = BreakScorer(tol=cfg["tolerance"])
    total, n = 0.0, 0
    for batch in loader:
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        total += break_loss(logits, batch["labels"], weights, cfg["focal_gamma"]).item()
        n += 1
        pred = acc.pad_across_processes(logits.argmax(-1), dim=1, pad_index=IGNORE)
        gold = acc.pad_across_processes(batch["labels"], dim=1, pad_index=IGNORE)
        pred, gold = acc.gather_for_metrics((pred, gold))
        for p, g in zip(pred.tolist(), gold.tolist(), strict=True):
            keep = [i for i, x in enumerate(g) if x != IGNORE]
            scorer.add([g[i] for i in keep], [p[i] for i in keep])
    model.train()
    loss = acc.gather(torch.tensor([total / max(n, 1)], device=acc.device)).mean().item()
    return {"val_loss": loss, **scorer.result()}


def save(acc, out, step, model, tok):
    last = out / "last"
    acc.save_state(str(last))
    if acc.is_main_process:
        (last / "step.txt").write_text(str(step))
        acc.unwrap_model(model).save_pretrained(out / "model", safe_serialization=True)
        tok.save_pretrained(out / "model")
    acc.wait_for_everyone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    acc = Accelerator(mixed_precision=cfg["precision"])
    set_seed(cfg["seed"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if acc.is_main_process:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForTokenClassification.from_pretrained(
        cfg["model"],
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
        attn_implementation=cfg["attn"],
    )
    if cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()

    train_ds = load_split(cfg, "train")
    val_ds = load_split(cfg, "val")
    seed = cfg["seed"] + acc.process_index
    train_collate = Collator(tok, cfg["max_len"], train=True, seed=seed)
    val_loader = DataLoader(
        val_ds, batch_size=cfg["eval_batch_size"], collate_fn=Collator(tok, cfg["max_len"], False)
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    per_epoch = math.ceil(len(train_ds) / (cfg["batch_size"] * acc.num_processes))
    steps = cfg.get("steps") or cfg["epochs"] * per_epoch // cfg["grad_accum"]
    sched = get_cosine_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
    model, opt, val_loader = acc.prepare(model, opt, val_loader)
    acc.register_for_checkpointing(sched)
    weights = torch.tensor(cfg["class_weights"], dtype=torch.float, device=acc.device)

    step = 0
    if (out / "last" / "step.txt").exists():
        acc.load_state(str(out / "last"))
        step = int((out / "last" / "step.txt").read_text())
        acc.print(f"resumed at step {step}")

    log_path = out / "log.csv"
    fields = [
        "step",
        "epoch",
        "loss",
        "lr",
        "seconds",
        "val_loss",
        "any_f1",
        "paragraph_f1",
        "section_f1",
        "any_p",
        "any_r",
    ]
    if acc.is_main_process and not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fields).writeheader()

    def log(row):
        if acc.is_main_process:
            with open(log_path, "a", newline="") as f:
                csv.DictWriter(f, fields, extrasaction="ignore").writerow(row)
            acc.print(
                json.dumps(
                    {
                        k: round(v, 5) if isinstance(v, float) else v
                        for k, v in row.items()
                        if k in fields
                    }
                )
            )

    model.train()
    t0, running, micro = time.time(), 0.0, 0
    done_batches = step * cfg["grad_accum"]
    out_of_time = False
    while step < steps:
        epoch = done_batches // per_epoch
        loader = DataLoader(
            train_ds.shuffle(seed=cfg["seed"] + epoch),
            batch_size=cfg["batch_size"],
            collate_fn=train_collate,
            num_workers=cfg["num_workers"],
        )
        loader = acc.prepare(loader)
        loader = acc.skip_first_batches(loader, done_batches % per_epoch)
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            loss = break_loss(logits, batch["labels"], weights, cfg["focal_gamma"])
            acc.backward(loss / cfg["grad_accum"])
            running += loss.item()
            micro += 1
            done_batches += 1
            if done_batches % cfg["grad_accum"]:
                continue

            acc.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1

            if step % cfg["log_every"] == 0 or step == steps:
                row = {
                    "step": step,
                    "epoch": round(done_batches / per_epoch, 3),
                    "loss": running / micro,
                    "lr": sched.get_last_lr()[0],
                    "seconds": round(time.time() - t0),
                }
                running, micro = 0.0, 0
                if step % cfg["eval_every"] == 0 or step == steps:
                    row.update(evaluate(model, val_loader, acc, cfg, weights))
                log(row)
            out_of_time = False
            if cfg.get("time_limit") and step % cfg["log_every"] == 0:
                late = torch.tensor([time.time() - t0 > 60 * cfg["time_limit"]], device=acc.device)
                out_of_time = bool(acc.reduce(late.int(), "max").item())
            if step % cfg["save_every"] == 0 or step == steps or out_of_time:
                save(acc, out, step, model, tok)
            if step >= steps or out_of_time:
                break
        if out_of_time:
            acc.print(f"time limit reached at step {step}")
            break


if __name__ == "__main__":
    main()
