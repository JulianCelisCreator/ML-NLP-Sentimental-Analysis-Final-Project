"""Prompt format, training examples and the act-conditioned generator used by the demo and the evaluation."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.annomi import ACTS, ROOT

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FINETUNED = ROOT / "checkpoints" / "generator"     # trained layers only (trainable.safetensors + meta.json)
TRAIN_LAST_LAYERS = 10                              # of 28: the rest of the model stays as pre-trained
CONTEXT_TURNS = 4       # previous utterances shown to the model
MIN_TARGET_WORDS = 3    # skip backchannels such as "Mm-hmm." as training targets

ACT_INSTRUCTIONS = {
    "open_question": "Ask one open question that invites the client to say more, ideally about their reasons for change.",
    "closed_question": "Ask one short closed question (answerable with yes, no or a fact).",
    "simple_reflection": "Give a simple reflection: briefly rephrase what the client just said, without adding meaning. "
                         "A reflection is a statement, not a question.",
    "complex_reflection": "Give a complex reflection: reflect the feeling or meaning behind what the client said, "
                          "for example both sides of their ambivalence. A reflection is a statement, not a question.",
    "information": "Give one short, relevant piece of information, in a neutral tone.",
    "advice": "Give one piece of advice respectfully, ideally after asking permission; never pressure the client.",
    "planning": "Help the client take a small, concrete step towards a plan for change.",
    "other": "Affirm the client's strengths or efforts, summarise briefly, or acknowledge what they said.",
}


def system_prompt(act: str, topic: str) -> str:
    return ("You are a counsellor using motivational interviewing: empathic, non-judgemental, evoking the client's own "
            f"reasons for change. The session is about: {topic}. You are talking directly to the client, in the second "
            "person; respond to what they just said. Reply with one or two short sentences in spoken English. "
            f"Your next move: {ACT_INSTRUCTIONS[act]}")


def messages(act: str, topic: str, history: list[tuple[str, str]]) -> list[dict]:
    """history: (speaker, text) pairs in order, speaker in {'therapist', 'client'}; the last one should be the client."""
    msgs = [{"role": "system", "content": system_prompt(act, topic)}]
    for who, text in history[-CONTEXT_TURNS:]:
        msgs.append({"role": "assistant" if who == "therapist" else "user", "content": text})
    if len(msgs) == 1:
        msgs.append({"role": "user", "content": "(The session is starting. Greet the client briefly and invite them "
                                                "to talk about why they came.)"})
    elif msgs[-1]["role"] != "user":
        msgs.append({"role": "user", "content": "(The client is waiting for you to speak.)"})
    return msgs


FILLERS = re.compile(r"\b(uh|um|uhm|er|ah)\b,?\s*", re.I)
STUTTER = re.compile(r"\b(\w+)(?:-\1\b)+", re.I)          # "and-and", "w-with" style repeats
FALSE_START = re.compile(r"\b\w{1,3}-(?=\w)")                  # "w-with" -> "with", "e-earlier" -> "earlier"


def tidy(text: str) -> str | None:
    """Spoken transcript -> clean training target; None for fragments (cut-off turns) that should not be learned."""
    t = text.strip()
    if t.startswith(("-", "—")) or t.endswith(("-", "--", "—")) or "--" in t or "[" in t:
        return None
    t = STUTTER.sub(r"\1", t)
    t = FALSE_START.sub("", t)
    t = FILLERS.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t if len(t.split()) >= MIN_TARGET_WORDS else None


def training_examples(utt: pd.DataFrame, split: str, quality: str = "high") -> list[dict]:
    """One example per therapist turn with a known act: the previous turns of the same session are the context."""
    out = []
    u = utt.reset_index(drop=True)
    for tid, g in u.groupby("transcript_id", sort=False):
        g = g.sort_values("turn")
        if g.split.iloc[0] != split or g.mi_quality.iloc[0] != quality:
            continue
        rows = g.to_dict("records")
        for i, r in enumerate(rows):
            if r["interlocutor"] != "therapist" or pd.isna(r["act_id"]) or r["n_words"] < MIN_TARGET_WORDS or i == 0:
                continue
            target = tidy(r["text"])
            if target is None:
                continue
            hist = [(p["interlocutor"], p["text"]) for p in rows[max(0, i - CONTEXT_TURNS):i]]
            out.append({"act": ACTS[int(r["act_id"])], "topic": r["topic"], "history": hist, "target": target})
    return out


DIRECTIVE = re.compile(r"\byou (need to|should|must|have to|'ve got to|got to)\b|\bi (want|need) you to\b", re.I)


THIRD_PARTY = re.compile(r"\b(your|the|my|a) (client|patient|customer)s?\b|\bclients\b", re.I)


def violates(act: str, text: str) -> bool:
    """Rules checked on a generated sentence: complete, addressed to the client, MI-consistent (reflections are
    statements, no directive language)."""
    if not text or len(text.split()) < 2 or not text.rstrip().endswith((".", "?", "!")):
        return True    # empty or cut off by the token limit
    if THIRD_PARTY.search(text):
        return True    # talks about "your client" as if the user were a counsellor
    if act in ("simple_reflection", "complex_reflection") and text.rstrip().endswith("?"):
        return True
    return bool(DIRECTIVE.search(text))


def clean(text: str) -> str:
    """Keep the first one or two sentences, without role tags or names the model may copy from the corpus style."""
    text = text.strip().split("\n")[0]
    text = re.sub(r"^(therapist|counsellor|counselor)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"^(hmm+|mm+|uh+|um+)[,.]?\s+", "", text, flags=re.I)     # leading fillers
    sents = re.split(r"(?<=[.?!])\s+", text)
    if len(sents) > 1 and not sents[-1].endswith((".", "?", "!")):
        sents = sents[:-1]                                                  # drop a sentence cut off mid-way
    text = " ".join(sents[:2]).strip()
    return text[:1].upper() + text[1:]


def load_model(path: Path | str | None = None, dtype=torch.bfloat16):
    """(tokenizer, model, name). `path` is a fine-tuned directory: either a full model (config.json, as saved for
    Qwen2.5-0.5B) or the trained layers only (meta.json + trainable.safetensors), applied on top of the base model.
    Without a path, the fine-tuned checkpoint is used when present, otherwise the zero-shot base model."""
    import json
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = Path(path) if path is not None else (FINETUNED if (Path(FINETUNED) / "meta.json").exists() else None)
    if path is not None and (path / "config.json").exists():
        tok = AutoTokenizer.from_pretrained(path)
        return tok, AutoModelForCausalLM.from_pretrained(path, dtype=dtype), f"fine-tuned on AnnoMI ({path.name})"
    if path is not None and (path / "meta.json").exists():
        meta = json.loads((path / "meta.json").read_text())
        tok = AutoTokenizer.from_pretrained(meta["base_model"])
        model = AutoModelForCausalLM.from_pretrained(meta["base_model"], dtype=dtype)
        missing = model.load_state_dict({k: v.to(dtype) for k, v in load_file(path / "trainable.safetensors").items()},
                                        strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        return tok, model, f"{meta['base_model'].split('/')[-1]} fine-tuned on AnnoMI"
    base = str(path) if path is not None else BASE_MODEL
    return AutoTokenizer.from_pretrained(base), AutoModelForCausalLM.from_pretrained(base, dtype=dtype), \
        f"{base.split('/')[-1]} zero-shot"


class TherapistGenerator:
    """Act-conditioned generator. Uses the fine-tuned checkpoint when present, otherwise the base model (zero-shot)."""

    def __init__(self, path: Path | str | None = None, device: str = "cpu", threads: int = 6):
        torch.set_num_threads(threads)
        self.tok, self.model, self.name = load_model(path, torch.float32 if device == "cpu" else torch.bfloat16)
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def generate(self, act: str, topic: str, history: list[tuple[str, str]], max_new_tokens: int = 70,
                 temperature: float = 0.7, seed: int | None = None, tries: int = 4) -> str:
        """Sample up to `tries` candidates and return the first that respects the MI rules (see `violates`)."""
        if seed is not None:
            torch.manual_seed(seed)
        prompt = self.tok.apply_chat_template(messages(act, topic, history), tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        text, fallback = "", ""
        for _ in range(tries):
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                      temperature=temperature, top_p=0.9, repetition_penalty=1.1,
                                      pad_token_id=self.tok.eos_token_id)
            text = clean(self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
            if not violates(act, text):
                return text
            if text.rstrip().endswith((".", "?", "!")) and not THIRD_PARTY.search(text):
                fallback = fallback or text    # complete and addressed to the client, only an MI rule broken
        return fallback or text

    @torch.no_grad()
    def batch_generate(self, items: list[dict], max_new_tokens: int = 60, seed: int = 0, batch: int = 16) -> list[str]:
        """Greedy-ish batched generation for evaluation (left padding)."""
        torch.manual_seed(seed)
        self.tok.padding_side = "left"
        texts = []
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            prompts = [self.tok.apply_chat_template(messages(x["act"], x["topic"], x["history"]), tokenize=False,
                                                    add_generation_prompt=True) for x in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                                      repetition_penalty=1.1, pad_token_id=self.tok.eos_token_id)
            texts += [clean(self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)) for o in out]
        return texts
