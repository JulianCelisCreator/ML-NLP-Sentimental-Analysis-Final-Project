# LUMA — Language Understanding for Motivational Assessment

A multi-agent learning system for motivational-interviewing dialogue.

Team 4 — Final Project, Machine Learning 2026-III, Universidad Distrital Francisco José de Caldas
(Prof. Carlos A. Sierra). Xiomara Salome Arias Arias · Julian David Celis Giraldo · Alejandro Gomez Moyano.

Three learning agents meet in simulated **motivational-interviewing (MI)** counselling sessions built from the
expert-annotated AnnoMI corpus:

| Agent | Role | Neural network | RL |
|---|---|---|---|
| **Therapist** (dialogue agent) | Picks one of 8 MI acts per turn; the environment realises it as a real AnnoMI therapist sentence | MLP Q-network over the W4 dialogue-state latent | Double DQN, replay, target network |
| **Client** (user simulator) | Replies with one of up to 24 real client sentences (change, neutral or sustain talk); cooperative or adversarial persona | Pointer network scoring candidate replies | PPO (one agent per persona) |
| **Evaluator** (supervisor) | Labels each client sentence; decides when to ask a human coder | Workshop 6 RoBERTa talk-type head, adapted online | Contextual bandit (trust / abstain) |

The environment always knows the **expert label** of every sentence, while the agents only see text vectors. That
makes it possible to measure what the evaluator *perceives* against what is *true*, which is the reward-hacking gap.

Design: [`docs/system_design.md`](docs/system_design.md) ([PDF](docs/system_design.pdf)). Final report: [`report/group4_final_project.pdf`](report/group4_final_project.pdf).
Presentation and video plan: [`report/presentation_and_video_plan.md`](report/presentation_and_video_plan.md); narration script:
[`report/video_script.md`](report/video_script.md); animations for the video: `report/video/` (`scripts/make_video_assets.py`).

## How each workshop is used

| Workshop | In LUMA |
|---|---|
| W1 baselines | Random, OARS-script, heuristic-MI and behaviour-cloned therapists; coherent, replay and stubborn clients; frozen evaluator (`src/agents/baselines.py`) |
| W2 deep learning | RoBERTa sentence vectors; the client-dynamics model that drives the hidden motivation (`src/pretrain.py`) |
| W3 reinforcement learning | DQN, PPO and the contextual bandit (`src/agents/rl_agents.py`) |
| W4 autoencoders | 89 → 16 dialogue-state autoencoder, 33% lower error than PCA-16 |
| W5 GANs | Realism discriminator whose log D(real) is part of the client's reward |
| W6 medical | Workshop 6 talk-type evaluator, MITI-style fidelity shaping, safety layer of the demo |

## Main results

Test sessions (never used for training or model selection), frozen W6 evaluator, mean of three seeds × 50 sessions.

| Therapist | Motivation gain, coherent client | Motivation gain, stubborn client | True change-talk ratio |
|---|---|---|---|
| **DQN, best on validation** | **+0.56** (±0.01) | **+0.53** | 0.86 |
| Heuristic MI rules (W1) | +0.46 | +0.18 | **0.87** |
| OARS script (W1) | +0.37 | +0.07 | 0.75 |
| Behaviour cloning (W1) | +0.16 | +0.05 | 0.63 |
| Random | +0.00 | +0.00 | 0.52 |

What the analysis found (report, Sections 6–7):
- **The therapist exploits the simulator.** It asks mostly open questions (R:Q 0.28), because the client dynamics learned
  from AnnoMI reward them. Experts advise when clients are ready and reflect when they resist, and the model learned that
  correlation.
- **The evaluator sees change talk that is not there.** It perceives 24–29% change talk in sessions that contain none.
  Audits reduce the gap by about a quarter, but the abstain bandit cannot catch confident errors.
- **Multi-agent training is non-stationary.** The evaluator's adaptation degraded a frozen therapist, so the last
  checkpoint is not the best one. The game on the true motivation gain has a saddle point (+0.43).
- **The learned clients collapsed to one talk type each.** Without the realism reward or the evaluator's adaptation,
  the adversarial client learned a mild deception of the evaluator.
- **The first run failed.** Its three failures (shared client, evaluator drift, therapist collapse) and their fixes are
  documented in `runs/train/arena_v1shared_s42`.

## Setup

Python 3.12–3.14 and Poetry.

```bash
poetry install                      # analysis environment
poetry install --with demo          # + CPU torch and Gradio for the interactive demo
```

Training uses PyTorch. The results were produced on an AMD Radeon RX 9060 XT (ROCm 7.2, torch 2.14.1); any torch build
works (`PYTHON=/path/to/python-with-torch`). Two external inputs are needed:

- **AnnoMI**, downloaded automatically from https://github.com/uccollab/AnnoMI (research use; cite Wu et al. 2022, 2023).
- **The Workshop 6 evaluator checkpoint** `final_rbase_full_ctx0_s43.pt` (RoBERTa talk-type classifier, 498 MB),
  attached to this repository's release `v1.0-final`. Put it in `checkpoints/w6/`:

  ```bash
  mkdir -p checkpoints/w6
  curl -L -o checkpoints/w6/final_rbase_full_ctx0_s43.pt \
    https://github.com/JulianCelisCreator/ML-NLP-Sentimental-Analysis-Final-Project/releases/download/v1.0-final/final_rbase_full_ctx0_s43.pt
  ```

  It is looked for in `checkpoints/w6/`, then in `../sexto_taller/checkpoints/` (next to the Workshop 6 repository);
  the environment variable `LUMA_W6_CHECKPOINT=/path/to/file.pt` overrides both. Both `python -m src.data.cache`
  (which builds `data/cache/`, needed by everything else) and the demo use it.

## Trained agents (skip training)

Every trained agent and the phase 1 models are in the release
[`v1.0-final`](https://github.com/JulianCelisCreator/ML-NLP-Sentimental-Analysis-Final-Project/releases/tag/v1.0-final).
Unpack them in the repository root to evaluate or run the demo without retraining:

```bash
curl -LO https://github.com/JulianCelisCreator/ML-NLP-Sentimental-Analysis-Final-Project/releases/download/v1.0-final/mi_arena_checkpoints_v1.0-final.tar.gz
tar xzf mi_arena_checkpoints_v1.0-final.tar.gz   # -> checkpoints/ (agents and phase 1 models, 9 MB)
curl -LO https://github.com/JulianCelisCreator/ML-NLP-Sentimental-Analysis-Final-Project/releases/download/v1.0-final/luma_generator_v1.0-final.tar.gz
tar xzf luma_generator_v1.0-final.tar.gz         # -> checkpoints/generator/ (last 10 layers of Qwen2.5-1.5B fine-tuned on AnnoMI)
python -m src.demo.app                           # uses checkpoints/train/arena_s42/therapist_best.pt
```

The generator archive holds only the trained layers; the base model (Qwen2.5-1.5B-Instruct, about 3 GB) is downloaded
from Hugging Face on first use. Without the archive the demo chat still works: it falls back to the zero-shot base model (downloaded from
Hugging Face on first use) or, offline, to retrieved real sentences.

## Reproduce

```bash
python -m src.data.cache            # RoBERTa vectors + W6 evaluator outputs for all 9,699 utterances (GPU: ~1 min)
python -m src.pretrain              # phase 1: dynamics (W2), autoencoder (W4), discriminator (W5), behaviour cloning (W1)
python -m src.rollout               # W1 baseline grid -> runs/baselines/
scripts/run_final_grid.sh           # 3 main seeds + 5 ablations x 2 seeds (phases 2-5) -> runs/train/, checkpoints/train/
python -m src.evaluate              # figures and tables -> runs/evaluation/
python -m src.evaluate game         # zero-sum game on the true motivation gain
python -m src.generator.train       # W2 generator: fine-tune the last 10 layers of Qwen2.5-1.5B-Instruct on AnnoMI (GPU, ~5 min/epoch) -> checkpoints/generator/
python -m src.generator.evaluate    # generator vs retrieval vs zero-shot -> runs/generator/
scripts/build_report.py             # report/group4_final_project.pdf (needs: poetry install --with report)
python -m src.demo.app              # demo on http://127.0.0.1:7860 (local only): "Watch the agents" + "Talk to the therapist"
```

Tests: `python -m pytest -q` (16 tests: retrieval, splits, environment invariants, safety layer, generator prompts).

Every run is seeded; the validation/test pools use the Workshop 6 transcript split (`splits/`), and every configuration
is evaluated with common random numbers.

## Layout

```
src/data/            AnnoMI loading, the 8 MI acts, cache of vectors and evaluator outputs
src/environment/     corpus pools and retrieval, raw dialogue state, the MI session environment
src/agents/          networks (W2/W4/W5), W1 baselines, RL agents (DQN, PPO pair, adaptive evaluator)
src/pretrain.py      phase 1
src/train.py         phases 2-5 (therapist vs scripted clients, co-training, arms race, population play)
src/evaluate.py      learning curves, strategy evolution, dynamics, payoff matrices and Nash, ablations
src/generator/       W2 transformer that writes the therapist's sentence for the act the DQN chose (demo chat)
src/demo/            Gradio demo: agents play a session ("Watch the agents") or a human plays the client
tests/               pytest suite
runs/                metrics and logs of every run; checkpoints/ holds the weights (release asset, see above)
```

## Safety and scope

The demo is a research prototype for a university course. It is not therapy, it is English-only, and it stops and shows
crisis lines (Colombia: Línea 192 opción 4; Bogotá: Línea 106; emergencies: 123) when risk phrases appear. Nothing
leaves the local machine.
