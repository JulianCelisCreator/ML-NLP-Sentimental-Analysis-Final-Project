"""LUMA session-review dashboard and the existing agent/practice views."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import gradio as gr

from ..data.annomi import TALK_TYPES

LOW_CONFIDENCE = 0.60
LABEL_NAMES = {"change": "Change Talk", "neutral": "Neutral Talk", "sustain": "Sustain Talk"}
LABEL_COLORS = {"change": "#96BFBA", "neutral": "#A09BBE", "sustain": "#D5AAA3"}
SPLIT_NAMES = {"test": "Test sessions", "validate": "Validation sessions", "train": "Training sessions"}
MASCOT = Path(__file__).parent / "assets" / "luma_mascot.webp"

CSS = """
:root {
  --luma-primary: #7DA5AD; --luma-secondary: #96BFBA; --luma-lavender: #A09BBE;
  --luma-yellow: #FFE1A3; --luma-ink: #202127; --luma-bg: #FAF7F6;
  --luma-surface: #FFFFFF; --luma-soft: #EDE8EF; --luma-rose: #D5AAA3;
  --luma-muted: #555660; --luma-line: #E2DEDF;
  --body-text-color: #202127; --block-label-text-color: #202127;
  color-scheme: light;
}
:root.dark, :root .dark { color-scheme: light; }
html, body, .gradio-container { background: var(--luma-bg) !important; color: #202127 !important; }
.gradio-container { max-width: none !important; padding: 0 !important; font-family: Inter, Manrope, 'Nunito Sans', system-ui, sans-serif !important; }
.gradio-container .prose, .gradio-container label, .gradio-container input, .gradio-container textarea,
.gradio-container [data-testid="block-info"] { color: #202127 !important; }
.gradio-container input:not([type="radio"]):not([type="checkbox"]), .gradio-container textarea,
.gradio-container select, .gradio-container [role="combobox"], .gradio-container [role="listbox"] {
  background-color: #FFFFFF !important; color: #202127 !important; border-color: #D7D1D2 !important;
}
.gradio-container [role="option"], .gradio-container .options li, .gradio-container .option {
  background: #FFFFFF !important; color: #202127 !important;
}
.gradio-container [role="option"]:hover, .gradio-container [role="option"][aria-selected="true"],
.gradio-container .options li:hover, .gradio-container .option.selected {
  background: #E4EFED !important; color: #202127 !important;
}
.gradio-container input::placeholder, .gradio-container textarea::placeholder { color: #62636C !important; opacity: 1; }
h1, h2, h3, .luma-heading { font-family: Manrope, Inter, 'Nunito Sans', system-ui, sans-serif !important; color: var(--luma-ink) !important; }
#app-shell { display: block !important; min-height: 100vh; }
#luma-topbar { position: sticky; z-index: 20; top: 0; padding: 10px clamp(14px, 3vw, 38px); background: #fff; border-bottom: 1px solid var(--luma-line); box-shadow: 0 2px 10px rgba(32,33,39,.04); }
#topbar-inner { display: flex !important; align-items: center; justify-content: space-between; gap: 24px; max-width: 1680px; margin: 0 auto; }
#luma-main { width: min(100%, 1680px); min-width: 0; box-sizing: border-box; margin: 0 auto; padding: 26px clamp(14px, 3vw, 42px) 48px; }
#luma-brand { flex: 0 0 auto; }
.brand-lockup { display: flex; align-items: center; gap: 10px; }
.brand-lockup img { width: 46px; height: 46px; object-fit: contain; border-radius: 14px; background: #FAF7F6; }
.brand-name { margin: 0; font: 800 21px Manrope, sans-serif; letter-spacing: .06em; color: var(--luma-ink); }
.brand-tagline { margin: 1px 0 0; color: #484952; font-size: 10px; line-height: 1.35; }
.brand-slogan { margin: 0 0 0 12px; color: #365E67; font-size: 11px; font-weight: 700; white-space: nowrap; }
#topnav { flex: 1 1 auto; min-width: 0; }
#topnav .wrap { display: flex !important; flex-direction: row !important; flex-wrap: wrap; justify-content: flex-end; gap: 4px !important; }
#topnav label { border: 0 !important; border-radius: 10px !important; padding: 8px 10px !important; color: #30313A !important; font-size: 12px; font-weight: 600; transition: background .16s ease, color .16s ease; }
#topnav label:hover { background: #F1F4F3 !important; color: #111217 !important; }
#topnav label:has(input:checked) { background: #E4EFED !important; color: #244F58 !important; font-weight: 800; }
#topnav input[type=radio] { position: absolute; width: 1px; height: 1px; opacity: 0; }
#topnav label:has(input:focus-visible) { outline: 2px solid #446F78; outline-offset: 2px; }
.page-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 18px; margin: 2px 0 22px; }
.page-header h1 { margin: 4px 0 6px; font: 800 clamp(24px, 3vw, 32px) Manrope, sans-serif; letter-spacing: -.035em; }
.page-header p { color: #494A54; margin: 0; font-size: 14px; }
.eyebrow { color: #365E67; font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: .12em; }
.pill { display: inline-flex; align-items: center; gap: 7px; border-radius: 999px; padding: 7px 11px; background: #E5EFED; color: #284F57; font-size: 11px; font-weight: 800; white-space: nowrap; }
.luma-hero { display: flex; justify-content: space-between; align-items: center; overflow: hidden; min-height: 148px; padding: 20px 26px; border-radius: 22px; background: linear-gradient(112deg, #E9F1EF, #F5F1F6 68%, #FFF8E9); border: 1px solid #E5ECEA; }
.luma-hero h1 { margin: 7px 0 6px; font: 800 clamp(24px, 3vw, 34px) Manrope, sans-serif; letter-spacing: -.04em; }
.luma-hero p { max-width: 620px; color: #41424B; margin: 0; font-size: 13px; line-height: 1.6; }
.luma-hero img { width: 126px; height: 126px; object-fit: contain; flex: 0 0 auto; margin: -4px 12px -8px 20px; }
.metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 13px; margin: 18px 0; }
.luma-card .metric-grid { grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 9px; }
.luma-card .metric-card { padding: 12px 13px; }
.metric-label, .metric-value, .metric-note { overflow-wrap: anywhere; }
.metric-card { min-height: 78px; background: #fff; border: 1px solid var(--luma-line); border-radius: 16px; padding: 15px 17px; box-shadow: 0 3px 14px rgba(69,70,94,.035); }
.metric-label { color: #454650; font-size: 11px; font-weight: 700; }
.metric-value { margin-top: 7px; color: var(--luma-ink); font: 800 23px Manrope, sans-serif; }
.metric-note { margin-top: 2px; color: #575862; font-size: 10px; }
.luma-card { background: var(--luma-surface) !important; border: 1px solid var(--luma-line) !important; border-radius: 18px !important; padding: 18px !important; box-shadow: 0 4px 18px rgba(69,70,94,.035); }
.section-title { margin: 0 0 4px; font: 700 16px Manrope, sans-serif; color: var(--luma-ink); }
.section-subtitle { margin: 0 0 14px; color: #4D4E57; font-size: 11px; line-height: 1.5; }
.session-grid { display: grid; grid-template-columns: minmax(0, 1.7fr) minmax(285px, .9fr); gap: 16px; align-items: start; }
.toolbar { background: #fff; padding: 12px 14px; border: 1px solid var(--luma-line); border-radius: 15px; margin-bottom: 12px; }
#transcript-panel { max-height: 670px; padding: 7px 4px 4px; }
#transcript-panel > .html-container {
  max-height: 650px; overflow-y: auto !important; overscroll-behavior: contain;
  scrollbar-color: var(--luma-primary) var(--luma-soft);
}
#transcript-panel > .html-container::-webkit-scrollbar { width: 9px; }
#transcript-panel > .html-container::-webkit-scrollbar-track { background: var(--luma-soft); border-radius: 9px; }
#transcript-panel > .html-container::-webkit-scrollbar-thumb { background: var(--luma-primary); border-radius: 9px; }
.transcript-list { display: flex; flex-direction: column; gap: 12px; }
.turn { display: flex; gap: 10px; align-items: flex-start; }
.turn.client { flex-direction: row-reverse; }
.turn-avatar { width: 31px; height: 31px; flex: 0 0 31px; border-radius: 11px; display: grid; place-items: center; font-size: 10px; font-weight: 800; color: #fff; background: var(--luma-primary); }
.turn.client .turn-avatar { color: #55566C; background: #EFEAF3; }
.turn-body { max-width: 86%; min-width: 160px; }
.turn.client .turn-body { text-align: right; }
.turn-meta { display: flex; align-items: center; gap: 7px; margin: 0 2px 5px; color: #4B4C56; font-size: 10px; }
.turn.client .turn-meta { justify-content: flex-end; }
.turn-name { color: #202127; font-weight: 800; }
.turn-bubble { display: inline-block; padding: 11px 13px; border-radius: 5px 15px 15px 15px; background: #F0F5F4; color: #202127; font-size: 12px; line-height: 1.6; text-align: left; }
.turn.client .turn-bubble { border-radius: 15px 5px 15px 15px; background: #F2EFF5; }
.turn-foot { margin: 5px 2px 0; color: #4E4F58; font-size: 10px; }
.talk-badge { display: inline-block; border-radius: 999px; padding: 3px 8px; font-weight: 700; font-size: 9px; }
.talk-change { color: #234F48; background: #DDEEEA; }
.talk-neutral { color: #484363; background: #EAE7F1; }
.talk-sustain { color: #694640; background: #F3E4E1; }
.confidence-low { color: #66480E; background: #FFF2D6; }
.distribution { display: flex; flex-direction: column; gap: 11px; margin: 8px 0 16px; }
.dist-head { display: flex; justify-content: space-between; margin-bottom: 5px; font-size: 11px; }
.dist-head strong { font-weight: 700; }
.dist-track { height: 7px; border-radius: 99px; overflow: hidden; background: #F0EEF0; }
.dist-fill { height: 100%; border-radius: 99px; }
.insight-box { background: #F7F5F7; border-radius: 13px; padding: 13px; color: #363740; font-size: 11px; line-height: 1.65; }
.insight-box strong { color: var(--luma-ink); }
.review-note { background: #FFF7E8; color: #5C461B; border: 1px solid #F3E6C9; padding: 11px 12px; border-radius: 12px; font-size: 10px; line-height: 1.55; }
.ig-text { padding: 14px; border-radius: 13px; background: #FAF7F6; line-height: 2.1; color: var(--luma-ink); font-size: 13px; }
.ig-token { border-radius: 5px; padding: 2px 3px; }
.subtle { color: #4A4B54; font-size: 11px; line-height: 1.6; }
button.primary { background: var(--luma-primary) !important; border: 0 !important; border-radius: 12px !important; color: #fff !important; font-weight: 700 !important; }
button.primary:hover { background: #688F98 !important; }
button.secondary { border-radius: 12px !important; border-color: #C6D9D6 !important; color: #304F56 !important; }
input, textarea, select { border-radius: 11px !important; }
.tabitem { border: 0 !important; background: transparent !important; }
.arena-conversation { display: flex; flex-direction: column; gap: 14px; max-height: 690px; overflow-y: auto; padding: 8px 3px; }
.arena-session-meta { position: sticky; top: 0; z-index: 1; padding: 10px 12px; border-radius: 12px; background: #EAF2F1; color: #202127; font-size: 11px; font-weight: 700; }
.arena-exchange { display: flex; flex-direction: column; gap: 9px; }
.arena-turn { display: flex; align-items: flex-start; gap: 9px; }
.arena-turn.client { flex-direction: row-reverse; }
.arena-avatar { display: grid; place-items: center; width: 30px; height: 30px; flex: 0 0 30px; border-radius: 10px; background: #7DA5AD; color: #101318; font-size: 9px; font-weight: 900; }
.arena-turn.client .arena-avatar { background: #EDE8EF; }
.arena-copy { max-width: min(88%, 660px); }
.arena-turn.client .arena-copy { text-align: right; }
.arena-meta { margin: 0 2px 4px; color: #363740; font-size: 10px; font-weight: 800; }
.arena-bubble { display: inline-block; padding: 10px 13px; border-radius: 4px 14px 14px 14px; background: #EEF4F2; color: #202127; font-size: 12px; line-height: 1.55; text-align: left; }
.arena-turn.client .arena-bubble { border-radius: 14px 4px 14px 14px; background: #F0EDF4; }
.arena-labels { display: flex; flex-wrap: wrap; gap: 5px; margin: 5px 0 0; color: #282932; font-size: 10px; }
.arena-turn.client .arena-labels { justify-content: flex-end; }
.arena-tag { display: inline-block; border-radius: 999px; padding: 3px 7px; background: #EAE7F1; color: #363248; font-weight: 700; }
.arena-tag.match { background: #DDEEEA; color: #234F48; }
.arena-tag.mismatch { background: #F3E4E1; color: #694640; }
.arena-tag.human-review { background: #FFF2D6; color: #66480E; }
/* ---------- responsive layout ---------- */
/* Gradio wraps the app in padded containers; the LUMA layout sets its own margins (#luma-main, #luma-topbar). */
.app, .main, .gradio-container .app, .gradio-container .main { padding: 0 !important; max-width: 100% !important; }
#app-shell, #luma-topbar { width: 100% !important; max-width: 100% !important; margin: 0 !important; box-sizing: border-box; }
#luma-topbar { border-radius: 0 !important; }
img, svg, video, canvas { max-width: 100%; }
.turn-bubble, .arena-bubble, .insight-box, .ig-text { overflow-wrap: anywhere; }
.gradio-container .prose table { display: block; max-width: 100%; overflow-x: auto; }
@media (max-width: 1050px) {
  .session-grid { grid-template-columns: 1fr; }
  #topbar-inner { flex-wrap: wrap; gap: 10px; }
}
@media (max-width: 700px) {
  /* top bar: brand on one line, navigation as a single horizontally scrollable strip */
  #topbar-inner { align-items: stretch; flex-direction: column; gap: 8px; }
  #luma-topbar { padding: 8px 12px; }
  .brand-lockup img { width: 38px; height: 38px; }
  .brand-name { font-size: 18px; }
  .brand-slogan { display: none; }
  #topnav .wrap { flex-wrap: nowrap !important; justify-content: flex-start; gap: 2px !important; overflow-x: auto;
                  scrollbar-width: none; -webkit-overflow-scrolling: touch; padding-bottom: 2px; }
  #topnav .wrap::-webkit-scrollbar { display: none; }
  #topnav label { flex: 0 0 auto; white-space: nowrap; padding: 7px 9px !important; font-size: 11px; }
  /* page */
  #luma-main { padding: 14px 10px 28px; }
  .page-header { flex-direction: column; gap: 8px; margin-bottom: 14px; }
  .luma-hero { min-height: 0; padding: 16px; border-radius: 16px; }
  .luma-hero img { display: none; }
  .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin: 12px 0; }
  .metric-card, .luma-card .metric-card { min-height: 0; padding: 10px 11px; border-radius: 12px; }
  .metric-value { font-size: 19px; }
  .luma-card { padding: 12px !important; border-radius: 14px !important; }
  .toolbar { padding: 8px; border-radius: 12px; }
  /* every row of controls stacks into one column */
  .gradio-container .row:not(#topbar-inner) { flex-direction: column !important; gap: 8px !important; }
  .gradio-container .row:not(#topbar-inner) > * { min-width: 0 !important; width: 100% !important; flex: 1 1 auto !important; }
  .luma-row, .luma-row .form { flex-direction: column !important; flex-wrap: nowrap !important; align-items: stretch !important; }
  .luma-row > *, .luma-row .form > * { min-width: 0 !important; width: 100% !important; max-width: 100% !important;
                                       flex: 1 1 auto !important; }
  .gradio-container button.primary, .gradio-container button.secondary { width: 100%; min-height: 44px; }
  /* conversations */
  #transcript-panel, #transcript-panel > .html-container { max-height: 70vh; }
  .arena-conversation { max-height: 70vh; }
  .turn-body, .arena-copy { max-width: calc(100% - 40px); min-width: 0; }
  .turn-bubble, .arena-bubble { font-size: 13px; }
}
@media (max-width: 380px) {
  .metric-grid { grid-template-columns: 1fr; }
}
"""

NAV_ITEMS = [
    "◈  Dashboard", "▤  Sessions", "＋  New Analysis", "▧  Reports",
    "◷  History", "⚙  Settings", "◎  Agent Arena", "♡  Practice Sandbox",
]


def _escape(value) -> str:
    return html.escape(str(value), quote=True)


def _positions(engine, transcript_id: str) -> np.ndarray:
    ids = engine.c.utt.transcript_id.astype(str).to_numpy()
    return np.flatnonzero(ids == str(transcript_id))


def _session_options(engine, split: str = "all") -> list[tuple[str, str]]:
    utt = engine.c.utt
    options = []
    for transcript_id, group in utt.groupby("transcript_id", sort=False):
        split_name = str(group.split.iloc[0])
        if split != "all" and split_name != split:
            continue
        if not group.interlocutor.eq("client").any():
            continue
        topic = str(group.topic.iloc[0]).title()
        label = f"{topic}  ·  #{transcript_id}  ·  {len(group)} turns"
        options.append((label, str(transcript_id)))
    return options


def _default_session(engine, split: str = "test") -> str:
    utt = engine.c.utt
    frame = utt.loc[utt.split.eq(split) & utt.interlocutor.eq("client")]
    counts = frame.groupby("transcript_id", sort=False).size()
    if counts.empty:
        counts = utt.loc[utt.interlocutor.eq("client")].groupby("transcript_id", sort=False).size()
    return str(counts.sort_values(ascending=False).index[0])


def _client_positions(engine, transcript_id: str) -> np.ndarray:
    positions = _positions(engine, transcript_id)
    if not len(positions):
        return positions
    is_client = engine.c.utt.iloc[positions].interlocutor.eq("client").to_numpy()
    return positions[is_client]


def _first_client_position(engine, transcript_id: str) -> str | None:
    rows = _client_positions(engine, transcript_id)
    return str(rows[0]) if len(rows) else None


def _turn_options(engine, transcript_id: str) -> list[tuple[str, str]]:
    utt = engine.c.utt
    positions = _client_positions(engine, transcript_id)
    return [(f"Turn {int(utt.iloc[pos].turn) + 1:02d}  ·  Client", str(pos)) for pos in positions]


def _label_class(label: str) -> str:
    return {"change": "talk-change", "neutral": "talk-neutral", "sustain": "talk-sustain"}.get(label, "")


def _render_transcript(engine, transcript_id: str, query: str = "", talk_filter: str = "All",
                       corrections: dict | None = None) -> str:
    positions = _positions(engine, transcript_id)
    if not len(positions):
        return '<div class="insight-box">Select a recorded session to review.</div>'
    corrections = corrections or {}
    query = query.strip().casefold()
    messages = []
    for pos in positions:
        row = engine.c.utt.iloc[pos]
        text = str(row.text)
        speaker = str(row.interlocutor)
        is_client = speaker == "client"
        probs = engine.c.eval_probs[pos] if is_client else None
        prediction = TALK_TYPES[int(np.argmax(probs))] if is_client else ""
        reviewed = corrections.get(str(pos))
        shown_label = reviewed or prediction
        if query and query not in text.casefold():
            continue
        if talk_filter == "Therapist only" and is_client:
            continue
        if talk_filter in LABEL_NAMES.values() and (not is_client or LABEL_NAMES[prediction] != talk_filter):
            continue
        badge = ""
        confidence_text = ""
        if is_client:
            badge = (f'<span class="talk-badge {_label_class(shown_label)}">'
                     f'{_escape(LABEL_NAMES.get(shown_label, shown_label))}</span>')
            confidence = float(np.max(probs))
            confidence_class = " confidence-low" if confidence < LOW_CONFIDENCE else ""
            confidence_text = f'<span class="talk-badge{confidence_class}">{confidence:.0%} confidence</span>'
            if reviewed:
                confidence_text += '<span class="subtle">reviewed</span>'
        else:
            act = "" if pd.isna(row.act) else str(row.act).replace("_", " ")
            badge = f'<span class="subtle">{_escape(act.title())}</span>' if act else ""
        turn = int(row.turn) + 1
        turn_label = "Client" if is_client else "Therapist"
        side = "client" if is_client else "therapist"
        avatar = "CL" if is_client else "TH"
        messages.append(
            f'<article class="turn {side}"><div class="turn-avatar">{avatar}</div><div class="turn-body">'
            f'<div class="turn-meta"><span class="turn-name">{turn_label}</span><span>Turn {turn:02d}</span>{badge}</div>'
            f'<div class="turn-bubble">{_escape(text)}</div>'
            f'<div class="turn-foot">{confidence_text}</div></div></article>'
        )
    if not messages:
        return '<div class="insight-box">No interventions match these filters.</div>'
    return '<div class="transcript-list">' + "".join(messages) + "</div>"


def _distribution_html(counts: dict[str, int]) -> str:
    total = max(1, sum(counts.values()))
    rows = []
    for label in ("change", "neutral", "sustain"):
        count = counts.get(label, 0)
        percent = count / total * 100
        rows.append(
            f'<div><div class="dist-head"><strong>{LABEL_NAMES[label]}</strong>'
            f'<span>{count} · {percent:.0f}%</span></div>'
            f'<div class="dist-track"><div class="dist-fill" style="width:{percent:.1f}%;'
            f'background:{LABEL_COLORS[label]}"></div></div></div>'
        )
    return '<div class="distribution">' + "".join(rows) + "</div>"


def _session_stats(engine, transcript_id: str) -> tuple[str, str, pd.DataFrame]:
    utt = engine.c.utt
    positions = _positions(engine, transcript_id)
    client_positions = _client_positions(engine, transcript_id)
    frame = utt.iloc[positions]
    client = utt.iloc[client_positions]
    topic = str(frame.topic.iloc[0]).title() if len(frame) else "Recorded session"
    split = str(frame.split.iloc[0]) if len(frame) else ""
    probs = engine.c.eval_probs[client_positions] if len(client_positions) else np.empty((0, 3))
    pred_ids = probs.argmax(axis=1) if len(probs) else np.array([], dtype=int)
    counts = {label: int(np.sum(pred_ids == i)) for i, label in enumerate(TALK_TYPES)}
    low_confidence = int(np.sum(probs.max(axis=1) < LOW_CONFIDENCE)) if len(probs) else 0
    change = counts["change"]
    denominator = change + counts["sustain"]
    ratio = change / denominator if denominator else 0.0
    review_count = low_confidence
    stats = (
        f'<div class="metric-grid">'
        f'<div class="metric-card"><div class="metric-label">Client interventions</div>'
        f'<div class="metric-value">{len(client_positions)}</div><div class="metric-note">in this transcript</div></div>'
        f'<div class="metric-card"><div class="metric-label">Change-talk ratio</div>'
        f'<div class="metric-value">{ratio:.0%}</div><div class="metric-note">model-perceived</div></div>'
        f'<div class="metric-card"><div class="metric-label">Review flags</div>'
        f'<div class="metric-value">{review_count}</div><div class="metric-note">confidence below {LOW_CONFIDENCE:.0%}</div></div>'
        f'<div class="metric-card"><div class="metric-label">Session source</div>'
        f'<div class="metric-value" style="font-size:16px">{_escape(SPLIT_NAMES.get(split, split))}</div>'
        f'<div class="metric-note">{_escape(topic)}</div></div></div>'
    )
    trend = pd.DataFrame([
        {"turn": int(utt.iloc[pos].turn) + 1,
         "score": float(engine.c.eval_probs[pos][2] - engine.c.eval_probs[pos][0])}
        for pos in client_positions
    ])
    return stats, _distribution_html(counts), trend


def _selected_detail(engine, row_index: str | None, corrections: dict | None = None) -> str:
    if row_index is None:
        return '<div class="insight-box">Choose a client intervention to inspect its prediction.</div>'
    try:
        pos = int(row_index)
        row = engine.c.utt.iloc[pos]
    except (ValueError, IndexError):
        return '<div class="insight-box">The selected intervention is unavailable.</div>'
    if str(row.interlocutor) != "client":
        return '<div class="insight-box">Talk-type predictions are shown for client interventions.</div>'
    probs = engine.c.eval_probs[pos]
    prediction = TALK_TYPES[int(np.argmax(probs))]
    confidence = float(np.max(probs))
    expert = str(row.talk_type)
    correction = (corrections or {}).get(str(pos))
    flag = ("<div class=\"review-note\"><strong>Professional review suggested.</strong> "
            f"Prediction confidence is below {LOW_CONFIDENCE:.0%}.</div>") if confidence < LOW_CONFIDENCE else ""
    reviewed = (f'<p><strong>Manual review:</strong> {_escape(LABEL_NAMES.get(correction, correction))}</p>'
                if correction else "")
    return (
        f'<div class="insight-box"><span class="eyebrow">Turn {int(row.turn) + 1:02d} · W6 model</span>'
        f'<p style="font-size:13px;color:#45465E;margin:9px 0">{_escape(row.text)}</p>'
        f'<p><strong>Model prediction:</strong> <span class="talk-badge {_label_class(prediction)}">'
        f'{LABEL_NAMES[prediction]}</span> &nbsp; <strong>{confidence:.0%}</strong></p>'
        f'<p><strong>Expert annotation:</strong> {_escape(LABEL_NAMES.get(expert, expert))}</p>'
        f'{reviewed}</div>{flag}'
    )


def _session_output(engine, transcript_id, split, query, talk_filter, selected_row, corrections):
    options = _session_options(engine, split)
    allowed = {value for _, value in options}
    if transcript_id not in allowed:
        transcript_id = options[0][1] if options else ""
    turn_options = _turn_options(engine, transcript_id) if transcript_id else []
    turn_values = {value for _, value in turn_options}
    if selected_row not in turn_values:
        selected_row = turn_options[0][1] if turn_options else None
    if transcript_id:
        stats, distribution, trend = _session_stats(engine, transcript_id)
        transcript = _render_transcript(engine, transcript_id, query, talk_filter, corrections)
        detail = _selected_detail(engine, selected_row, corrections)
    else:
        stats = distribution = '<div class="insight-box">No sessions are available for this split.</div>'
        trend = pd.DataFrame(columns=["turn", "score"])
        transcript = stats
        detail = stats
    return (
        gr.update(choices=options, value=transcript_id or None),
        transcript,
        gr.update(choices=turn_options, value=selected_row),
        stats,
        distribution,
        trend,
        detail,
        "",
    )


def _integrated_gradients(engine, text: str, target: int, steps: int = 24) -> tuple[list[tuple[str, float]], float]:
    encoded = engine.tok(text, truncation=True, max_length=128, return_tensors="pt")
    ids = encoded["input_ids"]
    attention = encoded["attention_mask"]
    special = (ids == engine.tok.cls_token_id) | (ids == engine.tok.sep_token_id)
    baseline_ids = torch.where(special, ids, torch.full_like(ids, engine.tok.pad_token_id))
    embeddings = engine.clf.encoder.embeddings.word_embeddings
    with torch.no_grad():
        actual = embeddings(ids)
        baseline = embeddings(baseline_ids)

    def probability(values):
        hidden = engine.clf.encoder(inputs_embeds=values, attention_mask=attention).last_hidden_state[:, 0]
        return torch.softmax(engine.clf.classifier(hidden), dim=-1)[:, target]

    gradient_sum = torch.zeros_like(actual)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    for start in range(0, steps, 8):
        alpha = alphas[start:start + 8].view(-1, 1, 1)
        values = (baseline + alpha * (actual - baseline)).requires_grad_(True)
        gradient, = torch.autograd.grad(probability(values).sum(), values)
        gradient_sum += gradient.sum(0, keepdim=True)
    attribution = ((actual - baseline) * gradient_sum / steps).sum(-1).squeeze(0)
    tokens = engine.tok.convert_ids_to_tokens(ids[0].tolist())
    special_ids = {engine.tok.cls_token_id, engine.tok.sep_token_id, engine.tok.pad_token_id}
    grouped: list[tuple[str, float]] = []
    current, score = "", 0.0
    for token_id, token, value in zip(ids[0].tolist(), tokens, attribution.tolist()):
        if token_id in special_ids:
            continue
        token = token.replace("Ġ", " ").replace("Ċ", " ")
        if token.startswith(" ") and current:
            grouped.append((current.strip(), score))
            current, score = "", 0.0
        current += token
        score += float(value)
    if current.strip():
        grouped.append((current.strip(), score))
    confidence = float(probability(actual).item())
    return grouped, confidence


def _ig_html(engine, row_index: str | None) -> str:
    if row_index is None:
        return '<div class="insight-box">Select a client intervention first.</div>'
    pos = int(row_index)
    row = engine.c.utt.iloc[pos]
    if str(row.interlocutor) != "client":
        return '<div class="insight-box">Integrated Gradients is available for client interventions.</div>'
    prediction = int(np.argmax(engine.c.eval_probs[pos]))
    words, confidence = _integrated_gradients(engine, str(row.text), prediction)
    max_abs = max((abs(score) for _, score in words), default=1e-8)
    spans = []
    for word, score in words:
        alpha = 0.14 + 0.48 * abs(score) / max_abs
        color = f"rgba(150, 191, 186, {alpha:.2f})" if score >= 0 else f"rgba(213, 170, 163, {alpha:.2f})"
        spans.append(f'<span class="ig-token" title="Attribution {score:+.4f}" style="background:{color}">'
                     f'{_escape(word)}</span>')
    return (
        f'<div class="ig-text">{" ".join(spans)}</div>'
        f'<p class="subtle">Integrated Gradients for <strong>{LABEL_NAMES[TALK_TYPES[prediction]]}</strong> '
        f'({confidence:.0%} probability). Teal supports the prediction; rose weighs against it. '
        "Attributions indicate model sensitivity, not clinical evidence or causal explanations.</p>"
    )


def _global_metrics(engine) -> tuple[str, str]:
    client_positions = np.flatnonzero(engine.c.talk_id >= 0)
    probs = engine.c.eval_probs[client_positions]
    prediction = probs.argmax(axis=1)
    counts = {label: int(np.sum(prediction == i)) for i, label in enumerate(TALK_TYPES)}
    low = int(np.sum(probs.max(axis=1) < LOW_CONFIDENCE))
    total = max(1, len(client_positions))
    ratio = counts["change"] / max(1, counts["change"] + counts["sustain"])
    cards = (
        f'<div class="metric-grid">'
        f'<div class="metric-card"><div class="metric-label">Recorded sessions</div>'
        f'<div class="metric-value">{engine.c.utt.transcript_id.nunique()}</div><div class="metric-note">AnnoMI corpus</div></div>'
        f'<div class="metric-card"><div class="metric-label">Client interventions</div>'
        f'<div class="metric-value">{total:,}</div><div class="metric-note">analyzed utterances</div></div>'
        f'<div class="metric-card"><div class="metric-label">Change-talk ratio</div>'
        f'<div class="metric-value">{ratio:.0%}</div><div class="metric-note">model-perceived, corpus-wide</div></div>'
        f'<div class="metric-card"><div class="metric-label">Review flags</div>'
        f'<div class="metric-value">{low:,}</div><div class="metric-note">confidence below {LOW_CONFIDENCE:.0%}</div></div></div>'
    )
    return cards, _distribution_html(counts)


def _history_frame(engine) -> pd.DataFrame:
    rows = []
    for transcript_id, group in engine.c.utt.groupby("transcript_id", sort=False):
        rows.append({
            "Session": str(transcript_id),
            "Topic": str(group.topic.iloc[0]).title(),
            "Split": SPLIT_NAMES.get(str(group.split.iloc[0]), str(group.split.iloc[0])),
            "Utterances": len(group),
            "Client turns": int(group.interlocutor.eq("client").sum()),
        })
    return pd.DataFrame(rows).sort_values(["Split", "Topic", "Session"]).reset_index(drop=True)


def _parse_transcript(text: str) -> list[tuple[str, str]]:
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            prefix, content = line.split(":", 1)
            speaker_key = prefix.strip().casefold()
            if speaker_key in {"therapist", "counsellor", "counselor", "interviewer"}:
                speaker = "therapist"
            elif speaker_key in {"client", "patient", "person"}:
                speaker = "client"
            else:
                speaker, content = "client", line
        else:
            speaker, content = "client", line
        content = content.strip()
        if content:
            entries.append((speaker, content))
    return entries


def _analyze_transcript(engine, text: str):
    if not text.strip():
        raise gr.Error("Paste a transcript before starting the analysis.")
    entries = _parse_transcript(text)
    if not any(speaker == "client" for speaker, _ in entries):
        raise gr.Error("The transcript needs at least one client utterance to analyze.")
    rows = []
    for turn, (speaker, content) in enumerate(entries, start=1):
        if speaker == "client":
            probs, _, _ = engine.perceive(content)
            label_id = int(np.argmax(probs))
            confidence = float(probs[label_id])
            rows.append({
                "Turn": turn, "Speaker": "Client", "Intervention": content,
                "Model prediction": LABEL_NAMES[TALK_TYPES[label_id]], "Confidence": confidence,
                "Manual review": "",
            })
        else:
            rows.append({
                "Turn": turn, "Speaker": "Therapist", "Intervention": content,
                "Model prediction": "Not classified", "Confidence": np.nan, "Manual review": "",
            })
    frame = pd.DataFrame(rows)
    client_rows = frame.loc[frame.Speaker.eq("Client")]
    flagged = int((client_rows.Confidence < LOW_CONFIDENCE).sum())
    summary = (
        f'<div class="insight-box"><strong>{len(client_rows)} client interventions analyzed.</strong> '
        f'{flagged} low-confidence prediction(s) flagged for professional review. '
        "Predictions support review and are not clinical diagnoses.</div>"
    )
    review_choices = [(f"Turn {int(row.Turn):02d} · {row['Model prediction']}", str(int(row.Turn)))
                     for _, row in client_rows.iterrows()]
    state = {"rows": rows}
    return frame, summary, gr.update(choices=review_choices, value=review_choices[0][1]), state, ""


def _save_analysis_review(turn_value, label, state):
    if state is None or turn_value is None:
        raise gr.Error("Run an analysis and select a client intervention first.")
    turn = int(turn_value)
    rows = [dict(row) for row in state["rows"]]
    target = next((row for row in rows if int(row["Turn"]) == turn and row["Speaker"] == "Client"), None)
    if target is None:
        raise gr.Error("The selected turn is not a client intervention.")
    target["Manual review"] = LABEL_NAMES[label]
    state = {"rows": rows}
    return pd.DataFrame(rows), state, f"Turn {turn:02d} marked as {LABEL_NAMES[label]} for this review."


def build_ui(engine, arena, start_session, respond_to_client) -> gr.Blocks:
    from .arena_view import CLIENTS, EVALUATORS, SPLITS, THERAPISTS

    mascot_data = base64.b64encode(MASCOT.read_bytes()).decode("ascii")
    mascot_uri = f"data:image/webp;base64,{mascot_data}"
    default_session = _default_session(engine)
    test_options = _session_options(engine, "test")
    split_values = {label: split for label, split in SPLITS.items()}
    default_turn = _first_client_position(engine, default_session)
    initial_stats, initial_distribution, initial_trend = _session_stats(engine, default_session)
    initial_transcript = _render_transcript(engine, default_session)
    initial_turn_options = _turn_options(engine, default_session)
    initial_detail = _selected_detail(engine, default_turn)
    global_cards, global_distribution = _global_metrics(engine)
    history = _history_frame(engine)

    with gr.Blocks(title="LUMA | Session Review", fill_height=True) as app:
        with gr.Row(elem_id="app-shell"):
            with gr.Column(scale=1, min_width=0, elem_id="luma-topbar"):
                with gr.Row(elem_id="topbar-inner"):
                    gr.HTML(
                        f'<div class="brand-lockup"><img src="{mascot_uri}" alt="LUMA friendly robot mascot">'
                        '<div><h1 class="brand-name">LUMA</h1><p class="brand-tagline">'
                        'Language Understanding for Motivational Assessment</p></div>'
                        '<p class="brand-slogan">Understanding language, supporting change.</p></div>',
                        elem_id="luma-brand",
                    )
                    navigation = gr.Radio(NAV_ITEMS, value=NAV_ITEMS[0], show_label=False, elem_id="topnav")
            with gr.Column(scale=1, elem_id="luma-main"):
                corrections = gr.State({})
                with gr.Column(visible=True, elem_id="page-dashboard") as dashboard_page:
                    gr.HTML(
                        f'<section class="luma-hero"><div><span class="eyebrow">SESSION REVIEW · AnnoMI</span>'
                        '<h1>Understand the conversation.</h1><p>Review motivational language turn by turn. '
                        'LUMA highlights patterns for professional consideration; your expertise remains central.</p>'
                        '<span class="pill">● Local analysis · Research use</span></div>'
                        f'<img src="{mascot_uri}" alt="LUMA mascot"></section>'
                    )
                    gr.HTML(global_cards)
                    with gr.Row(elem_classes=["session-grid"]):
                        with gr.Column(scale=2, elem_classes=["luma-card"]):
                            gr.HTML('<h2 class="section-title">Recorded conversation</h2>'
                                    '<p class="section-subtitle">A real AnnoMI transcript, not a chatbot conversation.</p>')
                            with gr.Row(elem_classes=["toolbar", "luma-row"]):
                                split_filter = gr.Dropdown(
                                    choices=list(SPLITS.keys()), value=list(SPLITS.keys())[0],
                                    label="Session pool", scale=1,
                                )
                                session_selector = gr.Dropdown(
                                    choices=test_options, value=default_session, label="Recorded session", scale=2,
                                )
                            with gr.Row(elem_classes=["luma-row"]):
                                transcript_search = gr.Textbox(
                                    placeholder="Search words in this transcript", label="Search", scale=2,
                                )
                                transcript_filter = gr.Dropdown(
                                    choices=["All", *LABEL_NAMES.values(), "Therapist only"],
                                    value="All", label="Filter interventions", scale=1,
                                )
                            transcript_html = gr.HTML(initial_transcript, elem_id="transcript-panel")
                        with gr.Column(scale=1, elem_classes=["luma-card"]):
                            gr.HTML('<h2 class="section-title">Session analysis</h2>'
                                    '<p class="section-subtitle">W6 talk-type predictions. Low confidence is a review cue.</p>')
                            session_stats = gr.HTML(initial_stats)
                            gr.HTML('<div class="section-title" style="font-size:13px">Talk-type distribution</div>')
                            distribution_html = gr.HTML(initial_distribution)
                            trend_plot = gr.LinePlot(
                                value=initial_trend, x="turn", y="score", y_lim=[-1, 1], height=190,
                                title="Change-talk signal across client turns",
                            )
                            selected_turn = gr.Dropdown(
                                choices=initial_turn_options, value=default_turn, label="Inspect a client intervention",
                            )
                            detail_html = gr.HTML(initial_detail)
                            with gr.Row(elem_classes=["luma-row"]):
                                correction_label = gr.Dropdown(
                                    choices=[(LABEL_NAMES[label], label) for label in ("change", "neutral", "sustain")],
                                    value="change", label="Manual review",
                                )
                                save_correction = gr.Button("Save", size="sm", elem_classes=["secondary"])
                            review_status = gr.Markdown()
                            ig_button = gr.Button("Explain with Integrated Gradients", elem_classes=["secondary"])
                            ig_output = gr.HTML()
                            gr.HTML('<p class="subtle">Labels are model estimates, not diagnoses. '
                                    'Review low-confidence or consequential cases with a qualified professional.</p>')

                with gr.Column(visible=False, elem_id="page-sessions") as sessions_page:
                    gr.HTML('<div class="page-header"><div><span class="eyebrow">TRANSCRIPT LIBRARY</span>'
                            '<h1>Sessions</h1><p>Browse the research corpus by topic, split and session.</p></div>'
                            '<span class="pill">AnnoMI · research data</span></div>')
                    gr.HTML(global_cards)
                    gr.Dataframe(
                        value=history, label="Recorded sessions", interactive=False, show_search="search",
                        show_row_numbers=False, max_height=630, elem_classes=["luma-card"],
                    )

                with gr.Column(visible=False, elem_id="page-new-analysis") as new_analysis_page:
                    gr.HTML('<div class="page-header"><div><span class="eyebrow">TRANSCRIPT WORKSPACE</span>'
                            '<h1>New analysis</h1><p>Paste a recorded interview to classify client turns. '
                            'Therapist turns are retained as context, not answered by a chatbot.</p></div>'
                            '<span class="pill">On-device inference</span></div>')
                    with gr.Row(elem_classes=["session-grid"]):
                        with gr.Column(scale=1, elem_classes=["luma-card"]):
                            analysis_input = gr.Textbox(
                                lines=14, label="Transcript",
                                placeholder="Therapist: What matters to you about this change?\\n"
                                            "Client: I want to feel healthier.\\n"
                                            "Therapist: What have you tried so far?",
                            )
                            analyze_button = gr.Button("Analyze transcript", variant="primary")
                            analysis_summary = gr.HTML()
                            gr.HTML('<p class="subtle">Use one utterance per line. Prefix lines with Therapist: or '
                                    'Client:. Unprefixed lines are treated as client utterances.</p>')
                        with gr.Column(scale=2, elem_classes=["luma-card"]):
                            analysis_state = gr.State(None)
                            analysis_table = gr.Dataframe(
                                headers=["Turn", "Speaker", "Intervention", "Model prediction", "Confidence", "Manual review"],
                                datatype=["number", "str", "str", "str", "number", "str"],
                                label="Intervention-level results", interactive=False, show_search="search",
                                max_height=470,
                            )
                            with gr.Row(elem_classes=["luma-row"]):
                                analysis_turn = gr.Dropdown(choices=[], label="Client turn to review", scale=2)
                                analysis_label = gr.Dropdown(
                                    choices=[(LABEL_NAMES[label], label) for label in ("change", "neutral", "sustain")],
                                    value="change", label="Corrected label", scale=1,
                                )
                            analysis_save = gr.Button("Save manual correction", elem_classes=["secondary"])
                            analysis_review_status = gr.Markdown()

                with gr.Column(visible=False, elem_id="page-reports") as reports_page:
                    gr.HTML('<div class="page-header"><div><span class="eyebrow">MODEL OUTPUT SUMMARY</span>'
                            '<h1>Reports</h1><p>Corpus-level model predictions, descriptive only.</p></div>'
                            '<span class="pill">Frozen W6 evaluator</span></div>')
                    gr.HTML(global_cards)
                    with gr.Row(elem_classes=["session-grid"]):
                        with gr.Column(scale=1, elem_classes=["luma-card"]):
                            gr.HTML('<h2 class="section-title">Predicted talk-type distribution</h2>'
                                    '<p class="section-subtitle">Across cached client utterances in the corpus.</p>')
                            gr.HTML(global_distribution)
                        with gr.Column(scale=1, elem_classes=["luma-card"]):
                            gr.HTML('<h2 class="section-title">Reading this report</h2>'
                                    '<div class="insight-box">The model estimates language categories, not motivation, '
                                    'readiness, diagnosis or treatment outcomes. Predictions can be wrong, especially '
                                    'when confidence is low. Use them as a prompt for expert review.</div>')
                            gr.HTML('<div class="review-note" style="margin-top:12px">This is a research prototype. '
                                    'Do not use it as a clinical decision system or with real clients.</div>')

                with gr.Column(visible=False, elem_id="page-history") as history_page:
                    gr.HTML('<div class="page-header"><div><span class="eyebrow">RESEARCH TRANSCRIPTS</span>'
                            '<h1>History</h1><p>Browse the included transcript archive. Personal analyses are not '
                            'saved between sessions.</p></div><span class="pill">Local corpus</span></div>')
                    gr.Dataframe(
                        value=history, label="Corpus history", interactive=False, show_search="search",
                        max_height=690, elem_classes=["luma-card"],
                    )

                with gr.Column(visible=False, elem_id="page-settings") as settings_page:
                    gr.HTML('<div class="page-header"><div><span class="eyebrow">PREFERENCES & SAFETY</span>'
                            '<h1>Settings</h1><p>How this research prototype handles your data and predictions.</p></div></div>')
                    with gr.Column(elem_classes=["luma-card"]):
                        gr.HTML('<h2 class="section-title">Privacy</h2><p class="subtle">The demo runs locally. '
                                'Typed transcripts and manual reviews are held in memory for the current browser session '
                                'and are not uploaded or persisted.</p><hr>'
                                '<h2 class="section-title">Model limitations</h2><p class="subtle">Talk-type predictions '
                                'support review only. They are not clinical diagnoses or recommendations and do not '
                                'replace a qualified professional’s judgment.</p><hr>'
                                '<h2 class="section-title">Review threshold</h2><p class="subtle">Predictions below '
                                f'{LOW_CONFIDENCE:.0%} confidence are flagged as low confidence in this interface.</p>')

                with gr.Column(visible=False, elem_id="page-agent-arena") as arena_page:
                    gr.HTML('<div class="page-header"><div><span class="eyebrow">SIMULATED MULTI-AGENT SESSION</span>'
                            '<h1>Agent arena</h1><p>Watch trained or scripted agents play a simulated session.</p></div>'
                            '<span class="pill">Research simulation</span></div>')
                    with gr.Row(elem_classes=["toolbar", "luma-row"]):
                        a_t = gr.Dropdown(THERAPISTS, value=THERAPISTS[0], label="Therapist")
                        a_c = gr.Dropdown(CLIENTS, value=CLIENTS[1], label="Client")
                        a_e = gr.Dropdown(EVALUATORS, value=EVALUATORS[0], label="Evaluator")
                    with gr.Row(elem_classes=["toolbar", "luma-row"]):
                        first_split = list(SPLITS)[0]
                        a_split = gr.Dropdown(list(SPLITS), value=first_split, label="Session pool")
                        a_topic = gr.Dropdown(arena.topics(first_split), value="random", label="Topic")
                        a_m0 = gr.Slider(0.05, 0.9, value=0.3, step=0.05, label="Client starting motivation")
                        a_seed = gr.Number(value=7, precision=0, label="Random seed")
                        a_delay = gr.Slider(0, 2, value=0.4, step=0.1, label="Turn delay")
                    arena_play = gr.Button("Play agent session", variant="primary")
                    with gr.Row(elem_classes=["session-grid"]):
                        with gr.Column(scale=3, elem_classes=["luma-card"]):
                            arena_transcript = gr.HTML(elem_id="arena-transcript")
                        with gr.Column(scale=2, elem_classes=["luma-card"]):
                            arena_summary = gr.Markdown()
                            arena_plot = gr.LinePlot(
                                x="turn", y="value", color="series", y_lim=[0, 1], height=300,
                                title="Hidden motivation (environment only)",
                            )

                with gr.Column(visible=False, elem_id="page-practice") as practice_page:
                    gr.HTML('<div class="page-header"><div><span class="eyebrow">INTERACTIVE RESEARCH SANDBOX</span>'
                            '<h1>Practice sandbox</h1><p>This is the existing live interaction demo. It is not a '
                            'recorded-session analysis and is not therapy.</p></div><span class="pill">Not for clinical use</span></div>')
                    state = gr.State(None)
                    with gr.Row(elem_classes=["session-grid"]):
                        with gr.Column(scale=3, elem_classes=["luma-card"]):
                            topic = gr.Dropdown(
                                engine.topics,
                                value="smoking cessation" if "smoking cessation" in engine.topics else "any",
                                label="Session topic",
                            )
                            mode = gr.Radio(
                                ["Generated by the transformer (W2)", "Retrieved real AnnoMI sentence"],
                                value="Generated by the transformer (W2)", label="Therapist sentence mode",
                            )
                            begin = gr.Button("Start sandbox session", variant="primary")
                            chat = gr.Chatbot(height=460, label="Sandbox transcript")
                            box = gr.Textbox(placeholder="Type a sample client response", label="Client turn")
                        with gr.Column(scale=2, elem_classes=["luma-card"]):
                            info = gr.Markdown("Start a sandbox session to inspect example outputs.")
                            score = gr.LinePlot(
                                x="turn", y="score", y_lim=[-1, 1],
                                title="Perceived change (+1) vs sustain (−1)", height=280,
                            )

        pages = [
            "Dashboard", "Sessions", "New Analysis", "Reports", "History", "Settings",
            "Agent Arena", "Practice Sandbox",
        ]
        page_columns = [
            dashboard_page, sessions_page, new_analysis_page, reports_page,
            history_page, settings_page, arena_page, practice_page,
        ]
        nav_to_page = dict(zip(NAV_ITEMS, pages))

        def select_page(value):
            page = nav_to_page[value]
            return [gr.update(visible=(name == page)) for name in pages]

        navigation.change(select_page, inputs=navigation, outputs=page_columns)

        session_outputs = [
            session_selector, transcript_html, selected_turn, session_stats,
            distribution_html, trend_plot, detail_html, ig_output,
        ]

        def change_split(label, query, talk_filter, reviewed):
            split = split_values[label]
            session_id = _default_session(engine, split)
            return _session_output(engine, session_id, split, query, talk_filter, None, reviewed)

        def change_session(session_id, split_label, query, talk_filter, selected, reviewed):
            return _session_output(
                engine, session_id, split_values[split_label], query, talk_filter, selected, reviewed,
            )

        split_filter.change(
            change_split,
            inputs=[split_filter, transcript_search, transcript_filter, corrections],
            outputs=session_outputs,
        )
        session_selector.change(
            change_session,
            inputs=[session_selector, split_filter, transcript_search, transcript_filter, selected_turn, corrections],
            outputs=session_outputs,
        )
        transcript_search.change(
            lambda session_id, query, talk_filter, reviewed: _render_transcript(
                engine, session_id, query, talk_filter, reviewed,
            ),
            inputs=[session_selector, transcript_search, transcript_filter, corrections],
            outputs=transcript_html,
        )
        transcript_filter.change(
            lambda session_id, query, talk_filter, reviewed: _render_transcript(
                engine, session_id, query, talk_filter, reviewed,
            ),
            inputs=[session_selector, transcript_search, transcript_filter, corrections],
            outputs=transcript_html,
        )
        selected_turn.change(
            lambda row_index, reviewed: _selected_detail(engine, row_index, reviewed),
            inputs=[selected_turn, corrections],
            outputs=detail_html,
        )

        def save_dashboard_review(row_index, label, reviewed, session_id, query, talk_filter):
            if row_index is None:
                raise gr.Error("Select a client intervention before saving a review.")
            reviewed = dict(reviewed or {})
            reviewed[str(row_index)] = label
            return (
                reviewed,
                _selected_detail(engine, row_index, reviewed),
                _render_transcript(engine, session_id, query, talk_filter, reviewed),
                "Manual review saved for this browser session.",
            )

        save_correction.click(
            save_dashboard_review,
            inputs=[selected_turn, correction_label, corrections, session_selector, transcript_search, transcript_filter],
            outputs=[corrections, detail_html, transcript_html, review_status],
        )
        ig_button.click(lambda row_index: _ig_html(engine, row_index), inputs=selected_turn, outputs=ig_output)

        analyze_button.click(
            lambda text: _analyze_transcript(engine, text),
            inputs=analysis_input,
            outputs=[analysis_table, analysis_summary, analysis_turn, analysis_state, analysis_review_status],
        )
        analysis_save.click(
            _save_analysis_review,
            inputs=[analysis_turn, analysis_label, analysis_state],
            outputs=[analysis_table, analysis_state, analysis_review_status],
        )

        a_split.change(
            lambda split: gr.update(choices=arena.topics(split), value="random"),
            inputs=a_split,
            outputs=a_topic,
        )
        arena_play.click(
            arena.play,
            inputs=[a_t, a_c, a_e, a_split, a_topic, a_m0, a_seed, a_delay],
            outputs=[arena_transcript, arena_summary, arena_plot],
        )
        begin.click(start_session, inputs=[topic, mode], outputs=[chat, state, info, score])
        box.submit(
            respond_to_client,
            inputs=[box, chat, state],
            outputs=[chat, state, info, score, box],
        )

    return app
