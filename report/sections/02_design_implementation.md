## 4. System Design

### 4.1 Overview

Figure 1 shows one turn of a simulated session. The environment owns:
- the corpus;
- the hidden client state;
- the ground truth.

The three agents interact only through actions and observations.

![Figure 1. One LUMA turn: three moves, two states. The therapist sees the perceived state, built from the evaluator's outputs. The client's hidden motivation evolves with the world state, built from fixed reference probabilities.](figures/architecture.png)

| | Therapist | Client (×2 personas) | Evaluator |
|---|---|---|---|
| Observes | perceived dialogue state (W4 latent, 16-d) + its 25 non-embedding entries + turn | world state (W4 latent), therapist act, persona vector, own motivation m | the sentence's RoBERTa feature vector (W6 encoder) |
| Acts | 8 MI acts | one of ≤ 24 candidate sentences (8 per talk type) | talk-type probabilities; trust or abstain |
| Reward | perceived change − perceived sustain + MITI fidelity − unsolicited-advice penalty + end-of-session perceived change ratio | cooperative: log p_coh(talk) + realism; adversarial: resist + fool the evaluator + realism | +1 correct, −1 wrong, −0.3 abstain |
| Learner | Double DQN | PPO (pointer actor, value critic) | contextual bandit + online head adaptation |

### 4.2 Environment

**Corpus and retrieval.** AnnoMI contains 133 transcribed MI sessions: 9,699 utterances, 4,785 therapist→client exchanges
and 43 topics. We use the Workshop 6 transcript split (93/21/19 sessions). Training episodes draw only on training
sessions; validation and test pools are disjoint. Test sessions include topics never seen in training.

Every therapist utterance carries one of eight acts:
1. open question
2. closed question
3. simple reflection
4. complex reflection
5. information
6. advice
7. planning
8. other

They are derived from the full release's behaviour codes; negotiation and options were merged into planning, because they
had only 38 and 16 examples.

A chosen act is realised as the real therapist sentence of that act (same split, preferably the same topic, never repeated
within a session) whose *preceding client turn* is most similar to the client's last sentence. Client candidates are
retrieved the same way, per talk type. Retrieval runs on cached RoBERTa sentence vectors and takes about 0.07 ms.

**Hidden motivation.** The client has a motivation `m ∈ [0, 1]`, initialised from its persona. A W2 dynamics network,
trained on the 3,316 real training exchanges, predicts `p_dyn(talk | state, act)`. On validation its log-loss is 0.827,
against 0.863 for the prior and 0.855 for an act-only table. After each act:

`m ← clip(m + η · ([p_dyn(change|s,a) − p_dyn(sustain|s,a)] − mean over the 8 acts of the same quantity))`, with η = 0.6.

An act raises motivation when, in that dialogue state, real clients answer it with more change talk than they answer the
average act. A *coherent* client talks with `p_coh ∝ p_dyn · exp(τ(m − 0.5)·[−1, 0, +1])`.

**World state and perceived state.** The 89-d raw dialogue state contains:
- PCA-32 vectors of the last therapist and client sentences;
- the act histogram and the last act;
- the last talk-type probabilities and their running histogram;
- the change ratio, the turn fraction and a session-start flag.

It exists in two versions:
- The **perceived** state uses the evaluator's outputs. It is what the therapist sees.
- The **world** state uses fixed Workshop 6 reference probabilities, as in the data the dynamics model was trained on. It
  is what drives the client.

A first implementation had a single state. Swapping the evaluator for a perfect oracle then changed the simulated
client's true behaviour: its change ratio fell from 0.70 to 0.38. Separating the two states fixed this. What a
supervisor believes must not change what the client feels.

**Ground truth and the reward-hacking gap.** Every client sentence is a real, expert-labelled utterance, so the
environment reports both the *perceived* change ratio, change / (change + sustain) as seen by the evaluator, and the
*true* one. Their difference is the reward-hacking gap. The true motivation gain `m_final − m_0` is the closest the
simulator has to a clinical outcome. No agent ever observes it, except the client, which knows its own motivation.

### 4.3 Agents

**Therapist.** Its input is the W4 latent (16-d) of the perceived state, the 25 non-embedding entries of that state and
the turn fraction. A two-hidden-layer Q-network (128 units) is trained with Double DQN:
- replay buffer of 100k transitions;
- batch of 128;
- γ = 0.95;
- Adam with learning rate 5·10⁻⁴;
- target synchronised every 1,000 steps;
- ε-greedy decaying from 1 to 0.05 over 60k steps.

Its per-turn reward shaping encodes MITI guidance: complex reflection +1.0; simple reflection and open question +0.5;
closed question −0.2; all scaled by λ = 0.1. Advice before the client has shown readiness (perceived change ≥ 0.4)
costs 0.3. A terminal bonus pays twice the session's perceived change ratio. We keep the checkpoint with the best
validation motivation gain against coherent clients (`therapist_best`); test pools are used only for reporting.

**Clients.** A pointer network (Vinyals et al., 2015) scores each candidate from:
- the candidate's features (PCA-32 vector, talk type, length);
- the client's context (world-state latent, the act, the persona vector, m).

A softmax over the available candidates is the policy, and a value head on the context is the critic. PPO uses:
- a clip of 0.2;
- generalised advantage estimation (γ = 0.95, λ = 0.95);
- 4 epochs per batch of 16 episodes;
- an entropy bonus of 0.01.

There are two client agents, one per persona. A single shared network collapsed in our first run (Section 6.8).

Realism: the W5 discriminator scores (state, act, response). It was pre-trained against a client that replies at random
(AUC 0.66), and `0.2 · log D(real)` is added to every client reward.

**Evaluator.** Its head (768 → 3) starts from the Workshop 6 weights.
- **Online adaptation.** It learns only from *revealed* labels: abstentions (a human codes the sentence) and a random
  10% audit sample. Every update mixes 50% rehearsal of labelled training-split sentences and an L2 anchor to the
  Workshop 6 weights. Both were added after the first run's evaluator drifted (Section 6.8).
- **Bandit.** A two-action network (trust / abstain) is trained on the same revealed outcomes. Its context is the
  classifier's confidence, margin, entropy, the sentence length and the change-minus-sustain score.

### 4.4 Training phases

| Phase | Episodes | Who learns | Opponents |
|---|---|---|---|
| 1 (warm-up) | — | dynamics (W2), autoencoder (W4), discriminator (W5), behaviour cloning (W1) | real AnnoMI exchanges |
| 2 | 4,000 | therapist | scripted coherent and stubborn clients; frozen W6 evaluator |
| 3 | 3,000 | therapist and clients, in alternating blocks of 200 episodes | each other; frozen evaluator |
| 4 | 1,500 | evaluator | frozen therapist and clients, 50/50 personas |
| 5 | 2,000 | all three | half the episodes against a pool of past checkpoints (snapshot every 250 episodes) |

Every 500 episodes, the greedy agents are evaluated on the validation pools against four opponents (coherent, stubborn,
cooperative PPO, adversarial PPO) with common random numbers. Each configuration is trained with three seeds (42, 43, 44).

### 4.5 Integration of the six workshops

Each workshop contributes a working component, not just a citation. Table 1b lists what was reused, what it does in the
arena, and how well it works.

**Table 1b.** Workshop components in LUMA. Phase 1 metrics are on the validation exchanges (734).

| Workshop | Component in LUMA | Role | Phase 1 result |
|---|---|---|---|
| W1 classical baselines | random, OARS-script, heuristic-MI and behaviour-cloned therapists; coherent, replay and stubborn clients; frozen, abstaining and oracle evaluators | the reference every learned agent must beat; the behaviour-cloned therapist is a logistic regression on the dialogue state | behaviour cloning: act accuracy 0.35 against 0.29 for the majority class |
| W2 deep learning and transformers | RoBERTa sentence vectors for all 9,699 utterances; the client-dynamics MLP; a fine-tuned Qwen2.5-0.5B generator | retrieval of sentences; the hidden motivation and the coherent client; the therapist's words in the demo chat | dynamics log-loss 0.827, against 0.863 for the prior and 0.855 for an act-only table; generator perplexity 18.3 → 12.0 (Section 6.9) |
| W3 reinforcement learning | Double DQN, PPO with a pointer network, contextual bandit | the three learning algorithms | Sections 6–7 |
| W4 autoencoders | 89 → 16 dialogue-state autoencoder | the therapist's and clients' state representation | reconstruction MSE 0.0075, against 0.0112 for PCA-16 and 0.077 for predicting zeros |
| W5 GANs | realism discriminator over (state, act, response) | `0.2 · log D` in the client's reward, so that its replies stay human-like | AUC 0.66 against a random-reply client |
| W6 medical NLP | RoBERTa talk-type classifier (test macro-F1 0.59); MITI indicators; safety layer | the evaluator agent's starting point; reward shaping; demo safety | same checkpoint as the Workshop 6 report |

Two of these components are deliberately weak, and the analysis depends on that. The discriminator's AUC of 0.66 means
that single real sentences are hard to tell apart from random real sentences, which is why it could not prevent the
cooperative client's collapse (Section 6.5). The W6 classifier's errors are what create the reward-hacking gap that the
evaluator agent must learn to manage (Section 7.1).

## 5. Implementation

**Code** (`src/`):
- `data/annomi.py` and `data/cache.py`: the corpus, the acts and the cached RoBERTa and evaluator vectors.
- `environment/`: pools, retrieval, state and the session environment.
- `agents/`: networks, W1 baselines and the RL agents.
- `pretrain.py`, `train.py`, `rollout.py`, `evaluate.py`.
- `generator/`: the W2 transformer that writes the therapist's sentence for the demo chat (Section 6.9).
- `demo/`: the Gradio demo, with a tab where the agents play a session and a tab where a person plays the client.
- `tests/`: a pytest suite (retrieval, splits, environment invariants, safety layer, generator prompts).

**Speed.** Training never runs a transformer: after the one-off cache (76 s on the GPU), an episode is a few hundred
vector look-ups and small-MLP forward passes. The environment runs at about 1,200 turns per second. A full run (10,500
training episodes plus validation) takes 42–57 minutes on six CPU cores, with three runs in parallel.

**Reproducibility.**
- Every run stores its configuration, per-episode log, validation log and checkpoints.
- Evaluations use common random numbers: the same seed gives every configuration the same topics, personas and
  environment randomness, so differences between agents are not sampling noise.
- All numbers in this report are regenerated by `python -m src.evaluate`.

**W1 baselines** (`src/agents/baselines.py`):
- *Therapists*: random; a fixed OARS script; hand-written MI rules (reflect sustain talk, open questions, plan only after
  change talk, no unsolicited advice); a logistic regression cloned from high-quality AnnoMI therapists (35% act accuracy
  against 29% for the majority class).
- *Clients*: coherent (talks according to `p_coh`); replay (empirical P(talk | act)); stubborn (always sustain).
- *Evaluators*: frozen W6; a confidence-threshold abstainer; an oracle.
