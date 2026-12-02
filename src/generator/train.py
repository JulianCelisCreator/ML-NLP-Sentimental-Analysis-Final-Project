"""Fine-tune the act-conditioned therapist generator on high-quality AnnoMI training sessions (GPU).

    ../segundo_taller/.venv/bin/python -m src.generator.train            # -> checkpoints/generator/, runs/generator/

Partial fine-tuning of Qwen2.5-1.5B-Instruct: the last 10 of its 28 transformer layers are trained (fp32 master weights,
bf16 autocast), the rest stays as pre-trained; loss on the therapist sentence only. (The first version fully fine-tuned
Qwen2.5-0.5B-Instruct; its results are kept in runs/generator_qwen0.5b/.)
The validation loss of the base model (zero-shot, same prompts) is logged first, so the gain of fine-tuning is measured.
"""

from __future__ import annotations

import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..data.annomi import ROOT
from .model import BASE_MODEL, FINETUNED, TRAIN_LAST_LAYERS, messages, training_examples

OUT = ROOT / "runs" / "generator"
CFG = {"seed": 42, "epochs": 2, "lr": 2e-5, "batch": 2, "grad_accum": 8, "max_len": 384, "warmup": 50,
       "weight_decay": 0.01, "train_last_layers": TRAIN_LAST_LAYERS}


def encode(tok, ex: dict, max_len: int):
    prompt = tok.apply_chat_template(messages(ex["act"], ex["topic"], ex["history"]), tokenize=False,
                                     add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(ex["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    p_ids = p_ids[-(max_len - len(t_ids)):] if len(p_ids) + len(t_ids) > max_len else p_ids   # keep the end of the context
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    return ids, labels


def collate(batch, pad_id):
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, :len(i)], lab[k, :len(l)], att[k, :len(i)] = torch.tensor(i), torch.tensor(l), 1
    return ids, lab, att


@torch.no_grad()
def val_loss(model, data, pad_id, device, batch=4):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(data), batch):
        ids, lab, att = (t.to(device) for t in collate(data[i:i + batch], pad_id))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        tgt = lab[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                                 ignore_index=-100, reduction="sum")
        tot += loss.item()
        n += (tgt != -100).sum().item()
    model.train()
    return tot / n


def main() -> None:
    random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    utt = pd.read_parquet(ROOT / "data" / "cache" / "utterances.parquet")
    train_ex, val_ex = training_examples(utt, "train"), training_examples(utt, "validate")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train = [encode(tok, e, CFG["max_len"]) for e in train_ex]
    val = [encode(tok, e, CFG["max_len"]) for e in val_ex]
    print(f"examples: train {len(train)}, validation {len(val)}", flush=True)

    # Partial fine-tuning: the base model in bf16, frozen; its last N transformer layers and the final norm in fp32,
    # trained. (Full fine-tuning of 1.5B parameters with Adam does not fit in 16 GB.)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(device)
    n_layers = model.config.num_hidden_layers
    train_prefixes = [f"model.layers.{i}." for i in range(n_layers - CFG["train_last_layers"], n_layers)] + ["model.norm."]
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(t) for t in train_prefixes)
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in trainable) / 1e6:.0f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M", flush=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    log = [{"epoch": 0, "val_loss": val_loss(model, val, pad_id, device)}]
    log[0]["val_ppl"] = math.exp(log[0]["val_loss"])
    print(f"zero-shot base model: val loss {log[0]['val_loss']:.3f}, perplexity {log[0]['val_ppl']:.1f}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    steps = CFG["epochs"] * math.ceil(len(train) / (CFG["batch"] * CFG["grad_accum"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / CFG["warmup"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    best, t0, step = float("inf"), time.time(), 0
    for epoch in range(1, CFG["epochs"] + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        running = []
        for b, i in enumerate(range(0, len(order), CFG["batch"])):
            ids, lab, att = (t.to(device) for t in collate([train[j] for j in order[i:i + CFG["batch"]]], pad_id))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / CFG["grad_accum"]
            loss.backward()
            running.append(loss.item() * CFG["grad_accum"])
            if (b + 1) % CFG["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        v = val_loss(model, val, pad_id, device)
        log.append({"epoch": epoch, "train_loss": float(np.mean(running)), "val_loss": v, "val_ppl": math.exp(v),
                    "minutes": (time.time() - t0) / 60})
        print(f"epoch {epoch}: train loss {np.mean(running):.3f}, val loss {v:.3f}, perplexity {math.exp(v):.1f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        if v < best:   # save only the trained layers, in bf16 (the rest is the public base model)
            best = v
            FINETUNED.mkdir(parents=True, exist_ok=True)
            save_file({n: p.detach().to(torch.bfloat16).cpu().contiguous() for n, p in model.named_parameters()
                       if p.requires_grad}, FINETUNED / "trainable.safetensors")
            (FINETUNED / "meta.json").write_text(json.dumps({"base_model": BASE_MODEL, "epoch": epoch, "val_loss": v,
                                                             "trained": train_prefixes}, indent=1))
    pd.DataFrame(log).to_csv(OUT / "training_log.csv", index=False)
    (OUT / "config.json").write_text(json.dumps(CFG | {"base_model": BASE_MODEL, "train_examples": len(train),
                                                       "val_examples": len(val)}, indent=1))
    print(f"saved {FINETUNED} (best val loss {best:.3f})")


if __name__ == "__main__":
    main()
