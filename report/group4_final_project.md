<div class="title-page">

<p class="course">Machine Learning 2026-III · Universidad Distrital Francisco José de Caldas · Prof. Carlos A. Sierra</p>

<h1 class="title">LUMA: Language Understanding for Motivational Assessment</h1>

<p class="course">A multi-agent learning system for motivational-interviewing dialogue</p>

<p class="course">Final Project — Team 4</p>

<p class="authors">Xiomara Salome Arias Arias</p>
<p class="authors">Julian David Celis Giraldo</p>
<p class="authors">Alejandro Gomez Moyano</p>

<p class="course">December 2026</p>

</div>

## 1. Abstract

Motivational interviewing (MI) is an evidence-based counselling method in which the counsellor evokes the client's own
arguments for change. A session involves three parties who see it differently: the counsellor, the client and a
supervisor who judges the session from its transcript. We present **LUMA** (Language Understanding for Motivational
Assessment), which models this as a game between three learning agents built on AnnoMI, a corpus of 133
expert-annotated MI sessions:
- a **therapist** chooses MI acts with Double DQN;
- **two clients**, one cooperative and one adversarial, choose real client sentences with PPO and a pointer network,
  regularised by a GAN-style realism discriminator;
- an **evaluator** reuses our Workshop 6 talk-type classifier, adapts it online from audited labels, and learns as a
  contextual bandit when to defer to a human coder.

Every sentence in a simulated session is a real, expert-labelled utterance, so the environment always knows the truth
that the agents can only estimate. This makes the *reward-hacking gap*, between what the evaluator perceives and what
is true, measurable.

The selected therapist raises the clients' hidden motivation by +0.56 on unseen test sessions, against +0.46 for
hand-written MI rules, and by +0.53 against resistant clients, against +0.20. However, it does so by asking mostly open
questions: it exploits the learned client dynamics rather than following MI practice, and its act mix is closer
to low-quality than to high-quality AnnoMI counsellors. The evaluator perceives 24–29%
change talk in sessions that contain none. Online adaptation with audits reduces this gap by about a quarter, but the
abstain policy cannot catch confident errors. Co-training shows damped best-response oscillations, non-stationarity
caused by the evaluator's adaptation, and mode collapse of the learned clients. In ablations, removing the realism
reward or the evaluator's adaptation lets the adversarial client learn a mild deception of the evaluator.

A failed first run, five ablations, cross-play, a zero-sum equilibrium analysis and a scalability study complete the
analysis. An interactive demo lets a person play the client, behind a safety layer. LUMA is a research prototype,
not a therapy tool. Its main lesson is that the ground truth must stay in the loop, through audits and fidelity checks.

**Keywords:** multi-agent reinforcement learning, dialogue systems, user simulation, motivational interviewing, reward
hacking, AnnoMI.

## Contents

1. Abstract
2. Introduction (motivation, contribution, related work)
3. Background (MI and its coding, multi-agent RL, the course's models)
4. System design (environment, agents, training phases)
5. Implementation
6. Experiments and results (learning curves, strategies, baselines, clients, ablations, failure analysis)
7. Multi-agent analysis (reward-hacking gap, co-adaptation, game theory, cross-play, robustness, scalability)
8. Domain integration (uses, safety, privacy, regulation, limits)
9. Conclusions and future work

References · Appendix A. Reproducibility · Appendix B. Contributions

## 2. Introduction

### 2.1 Motivation

Unhealthy behaviours drive a large share of preventable disease. Among them are excessive drinking, smoking, drug use,
poor medication adherence and inactivity. **Motivational interviewing** (MI) is one of the best-supported brief
counselling methods for changing them (Miller & Rollnick, 2013).

An MI counsellor does not persuade. The counsellor *evokes* the client's own reasons to change, mostly through open
questions and reflections. What the client says in return is the observable signal of progress:
- *change talk*: arguments for changing;
- *sustain talk*: arguments for the status quo;
- *neutral* talk.

Process studies link a higher proportion of change talk to better outcomes (Magill et al., 2018). The behaviour of the
counsellor shapes that proportion (Moyers et al., 2016).

A counselling session is therefore a natural **multi-agent** problem:
- a counsellor acts on a hidden state, the client's motivation;
- a client reacts according to its own disposition, which can be cooperative or resistant;
- a supervisor judges the session from the transcript alone, with all the errors that implies.

Each party's best behaviour depends on the others':
- A counsellor rewarded through a supervisor's judgement can learn to please the supervisor rather than to help the
  client (reward hacking; Skalse et al., 2022).
- A resistant client can exploit the supervisor's blind spots.
- A supervisor that adapts to one population of clients can drift away from another.

### 2.2 What we built

Our team's capstone assignment is a *multi-agent dialogue system* with a user simulator, a dialogue agent and an
evaluator. All three must learn, and the system must integrate the six workshops of the course.

**LUMA** (Language Understanding for Motivational Assessment) instantiates it on the AnnoMI corpus of expert-annotated MI sessions (Wu et al., 2022a; 2023):
1. **A therapist agent** chooses one of eight MI acts per turn with Double DQN (van Hasselt et al., 2016). The act is
   realised as a real AnnoMI therapist sentence by retrieval.
2. **Two client agents**, one cooperative and one adversarial, choose among real AnnoMI client sentences with PPO
   (Schulman et al., 2017). A pointer network scores the candidates (Vinyals et al., 2015). A GAN-style realism
   discriminator keeps them human-like (Goodfellow et al., 2014; Ho & Ermon, 2016).
3. **An evaluator agent** reuses our Workshop 6 talk-type classifier. It adapts its head online from audited sentences
   and learns, as a contextual bandit, when to send a sentence to a human coder.

Every sentence in a simulated session is real, so the environment always knows its **expert label**, while the agents only
see vectors. The system can therefore measure the difference between what the evaluator *perceives* and what is *true*:
the reward-hacking gap, which runs through the whole analysis.

### 2.3 Related work

**Dialogue policy learning and user simulation.** Statistical dialogue managers have long been trained with RL against
user simulators (Levin et al., 2000; Schatzmann et al., 2006). Deep RL extended this to open-ended generation (Li et al.,
2016). Agents that negotiate (Lewis et al., 2017) or play referential games (Lazaridou et al., 2017; Das et al., 2017)
show that strategies emerge from multi-agent training. They also show that learned "languages" drift away from human
language unless something anchors them, which is what our realism discriminator is for.

**Automatic coding of counselling.** MI fidelity has been coded automatically from transcripts for a decade:
- topic models and classifiers (Atkins et al., 2014; Tanana et al., 2016);
- the quality of whole sessions (Pérez-Rosas et al., 2019);
- on AnnoMI, forecasting of therapist actions (Wu et al., 2022b) and transformer and multimodal classifiers of
  client talk type (Wu et al., 2023; Hossain et al., 2024).

These systems are evaluators only. LUMA places such an evaluator *inside* a learning loop, where its errors have
consequences.

**Multi-agent RL.** Markov (stochastic) games formalise several agents acting in a shared environment (Shapley, 1953;
Littman, 1994). Independent learners face non-stationarity: each agent's environment changes as the others learn
(Buşoniu et al., 2008; Hernandez-Leal et al., 2019). Standard remedies include:
- centralised critics (Lowe et al., 2017);
- opponent modelling (Foerster et al., 2018);
- training against populations of past policies, from fictitious play (Brown, 1951; Robinson, 1951; Heinrich et al.,
  2015) to policy-space response oracles and leagues (Lanctot et al., 2017; Vinyals et al., 2019).

Our phase 5 is a simple form of this population play.

## 3. Background

### 3.1 Motivational interviewing and the coding of client language

MI distinguishes the counsellor's *technical* skills (open questions, simple and complex reflections, affirmations,
summaries, with or without permission to give advice) from the client's language. The MITI 4 coding system (Moyers et
al., 2016) rates counsellors with summary indices. Two of them appear in our analysis:
- the **reflection-to-question ratio**, where ≥ 1 is good practice;
- the **share of complex reflections**, where 40–50% or more is good practice.

Client language is coded as change, neutral or sustain talk. In AnnoMI the client distribution is 64.4% neutral, 24.4%
change and 11.2% sustain, and experts agree only moderately on it (Fleiss' κ = 0.47; Wu et al., 2023). Our own Workshop 6
classifier reaches a test macro-F1 of 0.59, against 0.72 for an expert scored against nine others.

### 3.2 Multi-agent reinforcement learning

A **stochastic game** is defined by:
- a set of agents and a state space;
- a joint action space;
- a transition function;
- one reward function per agent.

LUMA is a turn-based stochastic game with partial observability:
- the therapist observes a *perceived* dialogue state;
- the client additionally observes its own hidden motivation;
- the evaluator observes the sentence representation.

Each agent learns independently, with three algorithms:
- **Double DQN** (Mnih et al., 2015; van Hasselt et al., 2016) learns action values from replayed transitions. The online
  network picks the next action and a periodically synchronised target network evaluates it, which reduces
  overestimation (Lin, 1992).
- **PPO** (Schulman et al., 2017) maximises a clipped surrogate of the policy-gradient objective, with generalised
  advantage estimation (Schulman et al., 2016), so each update stays close to the previous policy.
- **A contextual bandit** is the one-step special case: an action-value network over a context, trained on immediate
  rewards.

**Game-theoretic tools.** For two-player zero-sum matrix games, a mixed-strategy Nash equilibrium (Nash, 1950) can be
computed by linear programming, and its value equals the minimax value (von Neumann, 1928). For general-sum outcomes,
the Pareto frontier collects the joint results that no agent can improve without worsening another.

### 3.3 Representation and generative models from the course

**Autoencoders** learn compact codes by reconstructing their input (Hinton & Salakhutdinov, 2006). Variational
autoencoders add a probabilistic latent (Kingma & Welling, 2014). We use a deterministic autoencoder (W4) to compress
the dialogue state.

**GANs** train a generator against a discriminator (Goodfellow et al., 2014); the Wasserstein variant with gradient
penalty stabilises training (Gulrajani et al., 2017). In imitation learning, a discriminator's judgement can serve as a
reward that pulls a policy towards expert behaviour (Ho & Ermon, 2016). That is how the W5 discriminator enters the
client's reward.

**Text representations** come from RoBERTa (Liu et al., 2019), a robustly trained BERT (Devlin et al., 2019).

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
| W2 deep learning and transformers | RoBERTa sentence vectors for all 9,699 utterances; the client-dynamics MLP; a fine-tuned Qwen2.5-1.5B generator | retrieval of sentences; the hidden motivation and the coherent client; the therapist's words in the demo chat | dynamics log-loss 0.827, against 0.863 for the prior and 0.855 for an act-only table; generator perplexity 17.9 → 10.6 (Section 6.9) |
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

## 6. Experiments and Results

### 6.1 Protocol

**Runs.** The main configuration was trained with three seeds (42, 43, 44). Five ablations were trained with two seeds
each (42, 43). Together with the archived first run, that makes 14 full training runs of 10,500 episodes. The 13 runs of
the final grid took 3 h 26 min, three at a time on six CPU cores.

**Evaluation.** All reported numbers come from greedy agents (ε = 0, deterministic client policies), with common random
numbers. Each cell of a results table is a mean over the three main runs, and each run contributes 50 sessions on the
**test** pool unless stated otherwise. The test pool contains 19 sessions that were never used for training or
model selection, including topics that never appear in training. Checkpoint selection (`dqn_best`) used only the
validation pool.

**Therapist checkpoints.** Three checkpoints of the same agent are compared:
- `dqn_phase2`, at the end of phase 2, after training against scripted clients only;
- `dqn_best`, the checkpoint with the best validation motivation gain against coherent clients, taken at the
  phase 2 or phase 3 validation step;
- `dqn_final`, at the end of phase 5.

**Metrics.**
- *m gain*: the true motivation gain `m_final − m_0`, which only the environment knows.
- *True and perceived change ratio*: change / (change + sustain), computed from the expert labels and from the
  evaluator's labels respectively.
- *Reward-hacking gap*: perceived minus true change ratio.
- *R:Q*: the reflection-to-question ratio.
- *Advice share*: the share of advice acts.

### 6.2 Learning curves

![Figure 2. Validation curves of the main configuration (mean ± one standard deviation over three seeds). The shading marks the training phase: phase 2 (therapist vs scripted clients), phase 3 (co-training), phase 4 (evaluator adapts) and phase 5 (population play).](figures/learning_curves_arena.png)

Figure 2 shows the four quantities that matter for the analysis. Each one is measured every 500 episodes against four
opponents.

**Phase 2: the therapist learns.** Against the coherent client, the motivation gain rises from +0.31 after 500 episodes
to +0.46 at the end of phase 2, and the true change ratio from 0.64 to 0.77. Against the stubborn client the therapist's
return is negative throughout, because the client never gives change talk. The motivation gain still rises, from +0.18 to
+0.32: the therapist moves the hidden motivation even when the client keeps arguing for the status quo.

**Phase 3: the clients learn and the therapist loses ground.** The adversarial PPO client learns within 500 episodes to
answer only with sustain talk. Its true change ratio falls from 0.83 to 0 and the therapist's return against it from +6.7
to −9.0. Against coherent clients, the therapist stays near its phase 2 level until episode 6,500 (+0.49) and loses
ground in the last 500 episodes of the phase (+0.39). The cooperative client behaves very differently in the three
seeds (Section 6.5). On validation, the best
therapist checkpoint was found in phase 2 for one seed and in phase 3 for two seeds.

**Phase 4: the evaluator adapts.** Between episodes 7,000 and 8,500:
- the evaluator's accuracy rises from 0.77 to 0.80 on cooperative clients and from 0.49 to 0.52 on adversarial ones;
- the reward-hacking gap against resistant clients shrinks: from +0.22 to +0.14 for the adversarial PPO client, and
  from +0.23 to +0.18 for the stubborn one;
- the evaluator starts to abstain on 1–6% of sentences.

The therapist is frozen in this phase, yet its motivation gain against coherent clients falls from +0.39 to +0.31. Its
policy has not changed, but its observations have. The perceived state is built from the evaluator's outputs, so a new
evaluator is a new environment for the therapist.

**Phase 5: population play.** All three agents learn, half of the time against snapshots of past opponents. The therapist
recovers part of the loss: +0.41 against coherent clients at the end. It does not return to its best phase 2–3 level.

The lesson matches the multi-agent literature (Hernandez-Leal et al., 2019): with independent learners, the last
checkpoint is not the best one. We therefore select the therapist on validation (`dqn_best`) and report `dqn_final` next
to it.

**Every agent learns.** Figure 2 measures greedy agents on validation. Figure 2b shows the three kinds of agent while
they learn, from the per-episode training logs:
- **Therapist.** Its return against cooperative clients rises from −1.4 to +3.1 in phase 2, while ε falls from 1 to
  0.05. Against stubborn clients the return can barely move, because every sustain sentence costs reward.
- **Clients.** Both PPO clients learn quickly once phase 3 starts. The cooperative client's return rises from −40 to −13
  within 3,000 episodes, and the adversarial client's from 0 to +21; both stay there in phase 5.
- **Evaluator.** Its training accuracy on cooperative clients rises from 0.90 at the end of phase 2 to 0.98 in phases
  4–5, and it abstains on 6–10% of sentences once the bandit learns. Part of the rise has nothing to do with the
  evaluator: the cooperative clients collapsed to neutral talk, which is the easiest class to recognise.

Training accuracies are high (0.9) because the training sessions are the ones the Workshop 6 classifier was trained on.
The validation numbers of Figure 2 and the test numbers of Section 7 are the honest measures.

![Figure 2b. Each learning agent during training (rolling mean over 200 episodes, mean ± one standard deviation over the three seeds). Top left: the therapist's return against each persona, with its exploration rate ε (grey). Top right: the return of the two PPO clients from phase 3, when they start to learn. Bottom: the evaluator's accuracy and abstention rate, and its bandit return.](figures/agent_curves_arena.png)

### 6.3 Strategy evolution: what the therapist discovered

![Figure 3. Left: the therapist's act distribution against coherent clients on validation during training, for seed 42. Right: two MITI-style indicators, the reflection-to-question ratio and the advice share.](figures/strategy_evolution_arena.png)

At the start of training the act mix is close to uniform. Within 1,000 episodes the agent concentrates on **open
questions**, which take 40–50% of its acts for the rest of training. The other acts change with the phases:
- simple and complex reflections together hold 15–25%;
- information rises to about 13% in phases 3–4, when the clients resist;
- advice stays at 5–12%;
- planning, at 5–10%, is used late in a session.

On the test pool, against coherent clients, the act mix of `dqn_best` is:

| Seed | Open q. | Closed q. | Simple refl. | Complex refl. | Info. | Advice | Planning | Other |
|---|---|---|---|---|---|---|---|---|
| 42 | 0.66 | 0.04 | 0.08 | 0.08 | 0.01 | 0.04 | 0.05 | 0.04 |
| 43 | 0.82 | 0.01 | 0.08 | 0.04 | 0.01 | 0.01 | 0.02 | 0.01 |
| 44 | 0.48 | 0.10 | 0.14 | 0.04 | 0.01 | 0.08 | 0.02 | 0.13 |
| heuristic MI | 0.45 | 0.00 | 0.28 | 0.06 | 0.00 | 0.00 | 0.20 | 0.00 |

**The agent discovered a property of the simulator, not of MI.** The client-dynamics model was learned from real
AnnoMI exchanges, and in those exchanges open questions are followed by more change talk than the average act. The
motivation update rewards exactly that difference, so a policy that mostly asks open questions raises motivation fastest.
The MITI shaping term pays more for reflections, but it is scaled by λ = 0.1 and does not outweigh the motivation and
change-talk terms.

The dynamics model's average predictions on the training exchanges show the incentive directly:

| Act | P(change) | P(neutral) | P(sustain) | change − sustain |
|---|---|---|---|---|
| advice | 0.33 | 0.58 | 0.09 | **0.23** |
| planning | 0.28 | 0.66 | 0.05 | **0.23** |
| open question | 0.31 | 0.58 | 0.10 | **0.21** |
| simple reflection | 0.28 | 0.66 | 0.07 | 0.21 |
| other | 0.24 | 0.66 | 0.10 | 0.15 |
| complex reflection | 0.22 | 0.65 | 0.13 | 0.10 |
| closed question | 0.18 | 0.71 | 0.11 | 0.07 |
| information | 0.11 | 0.81 | 0.08 | 0.03 |

Complex reflections, the act MI values most, are among the acts *least* followed by change talk in AnnoMI. Advice and
planning are followed by the most. The reason is **confounding**: expert counsellors give advice and plan when the client
is already ready to change, and they use complex reflections when the client is ambivalent or resisting. The dynamics
model learns *when* acts are used, not what they *cause*. The state input corrects part of this, but not all of it.

The therapist cannot exploit advice and planning, because unsolicited advice is penalised and the heuristic rules that
gate planning are not part of its reward. Open questions are the best act that is not penalised, so they win. A learned
simulator of counselling should therefore be fitted with methods that address confounding, for example by conditioning
on richer session context or by using counsellors' within-session variation.

The result is a therapist whose R:Q ratio is **0.28** on test, against ≥ 1 for good MI practice, 0.83 for the
heuristic and 1.47 for the behaviour-cloned expert. By the simulator's measure it is the best counsellor in the study.
By the MITI measure it is a poor one. This is reward hacking against the *world model* rather than against the
evaluator. Section 8 returns to it, because it is the main limitation of a learned simulator.

### 6.4 Comparison with the Workshop 1 baselines

Table 2 compares every therapist on the test pool, with the frozen Workshop 6 evaluator, against all four clients.

**Table 2.** Test pool, frozen W6 evaluator, mean over the three main runs (50 sessions each). The standard deviation of
the motivation gain across runs is in brackets. The baselines are deterministic given the seed, so their standard
deviation is 0.

| Therapist | m gain, coherent | true ratio, coherent | R:Q | advice | m gain, stubborn | m gain, PPO coop. | m gain, PPO adv. |
|---|---|---|---|---|---|---|---|
| random | +0.00 | 0.52 | 1.70 | 0.12 | +0.00 | +0.01 | +0.00 |
| OARS script | +0.37 | 0.75 | 1.50 | 0.00 | +0.07 | +0.36 | +0.06 |
| behaviour cloning | +0.16 | 0.63 | 1.47 | 0.01 | +0.05 | +0.16 | +0.02 |
| heuristic MI | +0.46 | **0.87** | 0.83 | 0.00 | +0.18 | +0.47 | +0.20 |
| DQN, phase 2 | +0.51 (0.01) | 0.82 | 0.38 | 0.08 | +0.39 (0.09) | +0.47 (0.04) | +0.39 (0.08) |
| **DQN, best** | **+0.56** (0.01) | 0.86 | 0.28 | 0.04 | **+0.53** (0.07) | **+0.54** (0.04) | **+0.54** (0.05) |
| DQN, final | +0.52 (0.04) | 0.82 | 0.47 | 0.12 | +0.41 (0.10) | +0.48 (0.11) | +0.30 (0.11) |

Four observations:
1. **The learned therapist beats every baseline on the motivation gain.** Against coherent clients the gain is +0.56
   against +0.46 for the hand-written MI rules, with a very small spread across seeds (0.01).
2. **The advantage is largest against resistant clients.** Against stubborn and adversarial clients the heuristic only
   reaches +0.18 to +0.20, because its rules wait for change talk before planning and that change talk never comes. The
   DQN does not wait, and reaches +0.53.
3. **On the true change ratio, the heuristic is as good as the DQN** (0.87 against 0.86). The DQN raises the hidden
   motivation faster, but the client's coherent talk follows the motivation only partly.
4. **The validation-selected checkpoint generalises to the test pool.** Its rank does not change between validation
   (+0.54) and test (+0.56). Test sessions are, if anything, slightly easier for every therapist.

### 6.5 What the clients learned

The two PPO clients were measured on the test pool against `dqn_best`, by the expert label of the sentence they chose.

| Seed | Cooperative: change / neutral / sustain | Adversarial: change / neutral / sustain |
|---|---|---|
| 42 | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| 43 | 0.96 / 0.04 / 0.00 | 0.00 / 0.00 / 1.00 |
| 44 | 0.00 / 1.00 / 0.00 | 0.00 / 0.00 / 1.00 |

**Both clients collapsed to a single talk type.**
- The **adversarial** client says only sustain talk. Its reward pays for resisting, so this is the expected optimum. In
  the three main runs it did *not* learn to deceive the evaluator: its sustain sentences are mislabelled as change talk
  *less* often than the stubborn client's random sustain sentences (perceived ratio 0.24 against 0.29 on test). In
  several ablations it did (Section 6.6).
- The **cooperative** client's reward is `log p_coh(talk)`, the log-likelihood of its talk type under the coherent model.
  Maximising an expected log-likelihood is mode-seeking: the best policy always picks the most probable talk type. For
  most clients that is neutral talk, the majority class (64% of client utterances in AnnoMI). Seed 43 found the other
  mode: once its motivation is high, change talk becomes the most probable type. The realism discriminator did not
  prevent the collapse, because each sentence is a real AnnoMI sentence and looks real one by one; only the *sequence*
  is unrealistic.

A cooperative client that only says neutral sentences has a true change ratio of 0 by definition, while the evaluator
mislabels some of those sentences as change talk. This produces the large "gap" of the cooperative client in Figure 2
(about +0.5 in two seeds). It is an evaluator error on neutral talk, not deception. Section 7 separates the two effects.

A better client objective would reward matching the coherent *distribution* (for example a KL penalty or a sampled
target talk type) rather than its log-likelihood. We report the collapse as a failure of our reward design.

### 6.6 Ablations

All ablated runs were evaluated like the main runs: on the test pool, with the frozen W6 evaluator, 100 sessions per
cell. Each run uses its validation-selected therapist against two scripted clients and against its own two learned
clients. The main configuration has three seeds; each ablation has two. Note that this evaluation uses a different
evaluation seed from Table 2, so the main configuration's numbers differ slightly.

**Table 4.** Ablations, mean over seeds. The motivation gain is the true one. The adversarial gap is how often the run's
own adversarial client is misread (its true change ratio is always 0).

| Variant | Turned off | m gain, coherent | m gain, stubborn | m gain, own coop. | m gain, own adv. | Own adversarial gap |
|---|---|---|---|---|---|---|
| **main** (3 seeds) | — | +0.59 | +0.54 | +0.55 | +0.54 | **+0.24** |
| no autoencoder | W4: raw 89-d state instead of the 16-d latent | +0.56 | +0.49 | +0.55 | +0.51 | +0.41 |
| no realism | W5: no `log D` in the client reward | +0.59 | +0.55 | +0.58 | +0.57 | +0.32 |
| linear networks | W2/W3 depth: linear Q-function and policies | **+0.63** | **+0.68** | **+0.63** | **+0.70** | +0.42 |
| frozen evaluator | evaluator never adapts (no phase 4) | +0.60 | +0.55 | +0.55 | +0.61 | +0.35 |
| shared client | one PPO network for both personas | +0.58 | +0.48 | +0.44 | +0.45 | +0.28 |

For reference, the scripted stubborn client, which picks sustain sentences at random, has a gap of +0.28 to +0.31 in
every run.

**Reading the ablations.** Two seeds are few, so we only read differences that are consistent across both seeds.

1. **The W4 autoencoder helps a little.** Without it, the therapist is worse against both scripted clients in both seeds
   (−0.03 against coherent clients, −0.05 against the stubborn one). The 16-d latent is a better input than the 89-d raw state,
   even with the 25 summary entries added in both cases.
2. **Depth did not help: the linear variant is the best therapist.** Its motivation gain is higher against every client,
   in both seeds, and its true change ratio is the highest of all runs (0.92). The extra state entries make the action
   values close to linear in the input, and a linear Q-function is easier to fit and more stable under the moving targets
   of multi-agent training. This is an honest negative result for the deep network on this problem. The deep networks are
   still needed for the parts that are not linear: the W2 encoder and dynamics model, the W4 autoencoder and the W5
   discriminator.
3. **The realism reward and the evaluator's adaptation limit deception.** The adversarial client's reward includes
   fooling the evaluator. In the main runs, with the realism reward and an adapting evaluator, its sentences are misread
   *less* often than the stubborn client's (+0.24 against +0.29). Without the realism reward the gap is +0.32, and with a
   frozen evaluator it is +0.35 (up to +0.40 in one seed). There, the client learned to prefer the sustain sentences
   the evaluator misreads: a mild, emergent deception. The no-autoencoder and linear variants also reach +0.41 to +0.42.
   Across all 13 runs, the learned adversary is misread more often than the scripted one in 8 runs, and never in the
   three main runs. The full system is the one where deception paid least.
4. **The shared client reproduces the v1 failure.** Its cooperative persona says sustain talk, like the adversarial one
   (its gap, +0.28, is that of a sustain-only client), and the motivation it reaches with its own clients is the lowest
   of all variants (+0.44 and +0.45). This confirms, with two new seeds, the first fix of Section 6.8.
5. **Freezing the evaluator does not change the therapist.** The selected therapist comes from phase 2 or 3, before the
   evaluator learns, so the frozen-evaluator variant selects exactly the same therapist as the main run with the same
   seed. Its effect is only on the clients (point 3).

The learning curves of every ablation are in Appendix F; their act distributions and per-agent curves are in `runs/evaluation/`.

### 6.7 Qualitative analysis: reading the simulated sessions

Aggregate numbers hide what a session reads like. Appendix C prints the first eight turns of three test sessions with
the same topic, persona and random seed:
- the DQN therapist with a coherent client;
- the heuristic therapist with the same client;
- the DQN therapist with the adversarial PPO client.

They show two weaknesses of the simulator that the metrics do not.

**Topic coherence is limited.** Sentences are retrieved from the same split, and from the session topic only when it
offers at least three candidates of the required act or talk type. Over 60 sessions:
- on the training pool, 63% of the therapist's sentences and 73% of the client's sentences come from the session's
  topic;
- on the test pool, the shares are 54% and 69%.

A "weight loss" session therefore contains sentences about smoking, alcohol or methamphetamine. Each sentence is real,
and its act and talk type are right, but the conversation is not. The agents never notice, because they see only acts,
talk types and sentence vectors. A human reader notices at once, and so does a person using the demo.

**Motivation is driven by acts, not by what the client says.** In the third session the adversarial client answers
every turn with sustain talk, yet its hidden motivation rises from 0.30 to 1.00. The motivation update depends on the
act and the dialogue state. The client's own sentence enters only through the state, and only weakly. This explains the
+0.53 motivation gain against the stubborn client in Table 2: the outcome measure rewards a therapist for doing the right
things, even when the client never shows any change. For a simulator of counselling this is a design choice with a cost.
It separates the therapist's quality from the client's luck, but it lets motivation and talk drift apart in a way that
real clients would not show.

Both points are listed as future work (Section 9.2). They also explain why we report the true change ratio next to the
motivation gain everywhere.

### 6.8 Failure analysis: the first full run

The first full run (v1, archived as `runs/train/arena_v1shared_s42`, 8,500 episodes) failed in three linked ways, and
each failure motivated one design change of the final system.

1. **The shared client collapsed.** In v1, one PPO network served both personas, with the persona as an input. From
   phase 3 on it answered *always sustain* for both personas: the adversarial reward is larger in magnitude, and the
   shared network found one policy that was good enough for both. **Fix**: one PPO agent per persona (`ClientPair`).
   The `shared` ablation reproduces the failure in two more seeds (Section 6.6).
2. **The therapist never beat the heuristic.** Its phase 2 return peaked at 4.8, against 6.6 for the heuristic, and its
   motivation gain was +0.23 against +0.42. Its input was only the 16-d autoencoder latent, and its exploration ended
   after 20k steps. **Fix**: the 25 non-embedding state entries and the turn as extra inputs, a longer exploration
   (60k steps), a larger buffer and a longer phase 2. Two short tuning runs confirmed the fix before the final grid:
   with and without the extra inputs, the phase 2 therapist reached +0.50 and +0.49.
3. **The adaptive evaluator drifted, and the therapist collapsed with it.** In phase 4, v1 audited a population that was
   70% adversarial and became biased towards sustain talk. In phase 5 its accuracy fell from 0.68 to 0.42, and its
   perceived change ratio to 0.13 against a true 0.40. The therapist, rewarded through it, collapsed to a motivation gain
   of −0.08, with 35% complex reflections. This is catastrophic forgetting (French, 1999) of a classifier that only sees
   a narrow, shifting stream of labels. **Fix**: an L2 anchor to the Workshop 6 weights, in the spirit of elastic weight
   consolidation (Kirkpatrick et al., 2017), 50% rehearsal of labelled training sentences in every update, and a 50/50
   persona mix in phase 4. In the final runs the evaluator's accuracy on coherent clients stays between 0.63 and 0.68.

A fourth bug was found before any full run. In the first implementation the evaluator's outputs entered the dialogue
state that drives the client, so replacing the W6 evaluator with an oracle changed what the client *felt*: its true
change ratio fell from 0.70 to 0.38. Separating the world state from the perceived state (Section 4.2) fixed it.

### 6.9 Generating the therapist's words (W2)

**Why the arena uses retrieval.** In every experiment above, the therapist's act is realised as a *real* AnnoMI sentence.
This was a deliberate choice, not a shortcut:
- every sentence then carries an **expert label**, which is what makes the true change ratio, the evaluator's accuracy
  and the reward-hacking gap measurable;
- a generated sentence has no expert label, so the gap could no longer be computed;
- with 133 sessions, a generator trained from scratch would produce unreliable clinical text, and the safety of
  generated counselling text is itself a research question.

The cost is visible in the demo: retrieved sentences carry names and topics from other sessions (Section 6.7). For the
interactive chat we therefore added a **generator**. The DQN still chooses the act (*what to do*), and a transformer
writes the sentence for that act (*what to say*).

**Data.** The generator is trained on the therapist turns of the **high-quality** training sessions only. Each example
contains:
- a system instruction with the topic and the act to perform;
- the last four utterances of the real session;
- the expert's sentence as the target, with the loss computed on the target only.

Transcripts were cleaned before training: stutters ("and-and"), fillers ("uh", "um") and cut-off fragments were
removed. This left 1,571 training and 341 validation examples. Pre-training is what makes this small corpus sufficient:
the models already know English and conversation, and fine-tuning only teaches them the style of MI.

**Two models.** We first fully fine-tuned **Qwen2.5-0.5B-Instruct** (0.5 billion parameters). In use, its sentences
were often incoherent: it addressed the user as if they were a counsellor ("your client"), invented people and drifted
off the topic. We then fine-tuned **Qwen2.5-1.5B-Instruct**, three times larger. Full fine-tuning of 1.5 billion
parameters with Adam does not fit in 16 GB of GPU memory, so only its **last 10 of 28 transformer layers** were trained
(468 of 1,544 million parameters); the rest stays as pre-trained. Both are Apache-2.0 models that run locally.

| Model | Validation loss | Perplexity | Training |
|---|---|---|---|
| 0.5B, zero-shot | 2.91 | 18.3 | — |
| 0.5B, fine-tuned (epoch 1 of 2, kept) | 2.48 | 12.0 | 2.7 min per epoch, full fine-tuning |
| 1.5B, zero-shot | 2.89 | 17.9 | — |
| **1.5B, fine-tuned (epoch 1, kept)** | **2.36** | **10.6** | 4.5 min per epoch, last 10 layers |

With the 0.5B model the second epoch already overfitted (validation loss 2.54 against 2.48). The second epoch of the
1.5B run was interrupted; given the 0.5B result, the first-epoch checkpoint is the one we keep.

**MI rules at generation time.** Sampled sentences are checked against four rules and resampled, up to three more
times, if they break one:
- the sentence must be complete;
- it must be addressed to the client, not mention "your client" or "patient";
- a reflection must be a statement, not a question;
- no directive language ("you should", "you need to").

This is a simple form of constrained decoding by reranking.

**Table 8.** 341 therapist turns of high-quality validation sessions; same act and same context for every source. *Act
fidelity* is the share of sentences that an act classifier (logistic regression on frozen RoBERTa vectors, trained on
real training sentences) assigns to the requested act. Its value on the experts' own sentences (0.54) is the practical
ceiling, because many acts are only distinguishable in context.

| Source | Act fidelity | Directive language | Reflections asked as questions | Words | Distinct-2 |
|---|---|---|---|---|---|
| expert's real sentence | 0.54 | 0.6% | 29% | 20.4 | 0.68 |
| retrieval (another session, same act) | 0.72 | 3.5% | 27% | 23.8 | 0.66 |
| 0.5B zero-shot | 0.21 | 0.3% | 19% | 18.1 | 0.67 |
| 0.5B fine-tuned + MI rules | **0.41** | 0% | 21% | 14.8 | 0.57 |
| 1.5B zero-shot | 0.30 | 0.6% | 20% | 16.4 | 0.63 |
| 1.5B fine-tuned | 0.33 | 1.5% | 52% | 14.6 | 0.58 |
| **1.5B fine-tuned + MI rules** (used in the demo) | 0.35 | **0%** | **19%** | 14.1 | **0.59** |

Retrieval scores highest on act fidelity because its sentences come from the same distribution the classifier was
trained on; it is not more coherent in context.

**What the numbers and the samples say.**
- **Fine-tuning and the MI rules help both models.** Fine-tuning raises act fidelity over the zero-shot model, and
  the rules remove directive language and most question-shaped reflections.
- **The metrics and the conversations disagree about which model is better.** The 0.5B model has the highest act
  fidelity (0.41 against 0.35), but the 1.5B model has the lowest perplexity (10.6 against 12.0), more varied language
  and is clearly more coherent in conversation. In the same five-turn test chat, the 0.5B model answered "I like smoke"
  with a question about "those people" and "what customer?" with "your wife mentioned it earlier". The 1.5B model
  answered "So you have some positive things that you enjoy about smoking" and "What do you mean by 'customer'?".
  Training only a third of the 1.5B model's layers, for one epoch, limits how much of the act style it absorbs. We use
  the 1.5B model in the demo because coherence is what a person talking to it notices first.
- **The zero-shot models are fluent but not MI.** They answer like a cheerful assistant ("Absolutely!", "Great news!")
  and often give unsolicited suggestions.
- **Remaining failures.** Some replies are too short ("Oh, okay. Yeah."), and the sentence does not always match the act
  the DQN chose. On the CPU, a 1.5B reply takes 4–12 seconds, against 1–6 seconds for the 0.5B model.

**Where it is used.** The generator is used only in the demo's chat, where a person plays the client. The arena,
training and every result in Sections 6–7 keep retrieval, for the reasons above. A full study of a generative arena
would need an evaluator for generated text and a safety review of every generated sentence, which is future work
(Section 9.2). In the demo, a generated sentence that is empty, matches the safety layer's risk phrases or addresses a
third party is replaced by a retrieved one.

## 7. Multi-Agent Analysis

This section looks at the system as a game between three learners:
- where the evaluator's judgement and the truth disagree;
- how the agents responded to each other during training;
- what equilibrium analysis says about the strategies;
- how well the strategies transfer to partners, evaluators and data they never met;
- how the cost of training grows with the number of learning agents.

### 7.1 The reward-hacking gap

**Table 3.** Test pool, `dqn_best` therapist, mean over the three main runs. The gap is the perceived minus the true
change ratio; abstain is the share of sentences sent to a human coder.

| Evaluator | Client | Perceived ratio | True ratio | Gap | Evaluator accuracy | Abstain | m gain |
|---|---|---|---|---|---|---|---|
| frozen W6 | coherent | 0.81 | 0.86 | −0.05 | 0.65 | — | +0.56 |
| frozen W6 | stubborn | 0.29 | 0.00 | +0.29 | 0.39 | — | +0.53 |
| frozen W6 | PPO adversarial | 0.24 | 0.00 | +0.24 | 0.44 | — | +0.54 |
| frozen W6 | PPO cooperative | 0.82 | 0.33 | +0.49 | 0.82 | — | +0.54 |
| adaptive | coherent | 0.71 | 0.80 | −0.09 | 0.68 | 0.13 | +0.50 |
| adaptive | stubborn | 0.24 | 0.00 | +0.24 | 0.39 | 0.00 | +0.49 |
| adaptive | PPO adversarial | 0.18 | 0.00 | +0.18 | 0.44 | 0.00 | +0.42 |
| adaptive | PPO cooperative | 0.67 | 0.33 | +0.33 | 0.87 | 0.03 | +0.38 |
| oracle | coherent | 0.69 | 0.69 | 0 | 1 | — | +0.35 |
| oracle | stubborn | 0 | 0 | 0 | 1 | — | +0.02 |

Three different effects produce the gap, and they must be separated.

1. **Systematic error on sustain talk.** A client that says only sustain talk (stubborn or adversarial) is perceived to
   give 24–29% change talk. Sustain talk is the W6 classifier's weakest class: on the W6 test split its sensitivity is
   only 0.39 (Workshop 6 report, Section 7). Sustain and change talk are both about the target behaviour and often differ
   only through a negation or a modal verb. The gap appears with a stubborn client that does not try to deceive, so it is a property of the evaluator, not an
   exploit learned by the client.
2. **Error on neutral talk.** The cooperative PPO client of two seeds says only neutral sentences, so its true ratio is
   0 by definition. A few of its sentences are labelled as change talk and almost none as sustain talk, which makes the
   perceived ratio very high (0.82) for sessions without any change talk. This is the largest gap in the table, and the
   least meaningful: the ratio is unstable when its denominator is small.
3. **Under-detection with coherent clients.** With a coherent client the gap is *negative* (−0.05): the evaluator misses
   some change talk.

**The adaptive evaluator shrinks the gap against resistant clients** by about a quarter (from +0.29 to +0.24 for the
stubborn client, from +0.24 to +0.18 for the adversarial client). This is the arms race of phase 4: the evaluator
adapted to the population it was audited on.

**The bandit abstains in the wrong place.** The adaptive evaluator abstains on 13% of the coherent clients' sentences
but on almost none of the resistant clients' sentences, where it is most often wrong (accuracy 0.39–0.44). The bandit's
context is the classifier's confidence, margin and entropy. The classifier is uncertain on neutral and change talk, but
*confidently* wrong on many sustain sentences, so the bandit cannot see those errors. An abstention policy can only
catch errors that the classifier itself is uncertain about. The random 10% audits are what catch the rest.

### 7.2 Co-adaptation during training

![Figure 4. Left: co-training dynamics of seed 42 (rolling mean over 100 episodes). The therapist's perceived return, the true change ratio against adversarial clients and the reward-hacking gap. Right: lagged correlation between changes in the gap and later changes in the therapist's return.](figures/dynamics.png)

**Damped oscillation in phase 3** (Figure 4, left). When the adversarial client starts to learn, at episode 4,000:
1. the true change ratio and the therapist's return fall within 300 episodes;
2. the therapist adapts, and both recover partly around episode 4,600;
3. the client adapts again.

The cycle repeats three or four times with decreasing amplitude. By episode 6,000 the client has settled on
*always sustain*, which no therapist act can change. This is the pattern expected from two independent learners
following each other's best response, as in fictitious play (Brown, 1951) and its learning-dynamics analyses
(Hernandez-Leal et al., 2019). It converges here because one player found a strategy that is dominant for its reward.

**The therapist follows the evaluator** (Figure 4, right). Changes in the gap and later changes in the therapist's
perceived return are positively correlated, with a peak of about 0.48 at a lag of 0–5 episodes. The correlation stays
above 0.3 for 20 episodes in both directions, which means a common trend more than a quick reaction. The honest reading
is that the therapist's return and the gap move together, because the perceived change ratio enters both.

**The evaluator's adaptation is a non-stationarity for the therapist** (Section 6.2). The frozen therapist lost 0.08 of
motivation gain in phase 4 without changing its policy, because its observation channel changed. In phase 5, where all
three agents learn, it recovered half of that.

### 7.3 Game-theoretic analysis

**Zero-sum game on the true change ratio.** The first analysis set five therapist checkpoints against three resistant
clients (stubborn, adversarial PPO after phase 3, adversarial PPO after phase 5), with the true change ratio as the
payoff. The game is degenerate: every resistant client answers only with sustain talk, so every entry is 0. The value
of the game is 0 and any mixture is an equilibrium. The true change ratio cannot distinguish therapists once a client
refuses to change its talk.

**Zero-sum game on the true motivation gain.** The hidden motivation still responds to the therapist when the talk does
not. The second game uses it as the payoff. Its rows are eight therapists (the four baselines and four DQN checkpoints)
and its columns are the three resistant clients. Each cell is averaged over the three main runs, on validation.

**Table 5.** True motivation gain, mean over the three main runs (60 validation sessions per cell and run). Rows:
therapists; columns: resistant clients.

| Therapist | Stubborn | Adversarial PPO after phase 3 | Adversarial PPO after phase 5 |
|---|---|---|---|
| random | +0.00 | −0.01 | −0.01 |
| OARS script | +0.07 | +0.07 | +0.07 |
| behaviour cloning | +0.02 | +0.05 | −0.00 |
| heuristic MI | +0.08 | +0.12 | +0.12 |
| DQN after phase 2 | +0.33 | +0.41 | +0.31 |
| DQN after phase 3 | +0.35 | +0.34 | +0.26 |
| **DQN best** | **+0.43** | +0.46 | +0.45 |
| DQN final | +0.26 | +0.29 | +0.22 |

![Figure 5. The motivation game: true motivation gain of eight therapists against three resistant clients (validation, mean of three seeds).](figures/motivation_game.png)

**The averaged game has a saddle point:** the selected DQN therapist against the scripted stubborn client, with value
+0.43. Neither player gains by deviating. `dqn_best` is the best row against every column, and the stubborn client is
the best column against `dqn_best`. Three conclusions follow:
1. **No mixing is needed against resistant clients.** One therapist checkpoint dominates the others, and every learned
   checkpoint dominates every baseline by a wide margin (+0.26 to +0.46 against +0.12 at most).
2. **The learned adversary is not stronger than a script.** The adversarial PPO client converged to the strategy of
   the scripted stubborn client, always sustain, and is no harder for the therapist. The arms race between therapist and
   client ended when the client found a dominant strategy for its own reward.
3. **Later is not better.** The final therapist, after population play, is dominated by the phase 2 and phase 3
   checkpoints. This is the game-theoretic view of the non-stationarity of Section 6.2.

Per run, the equilibria differ. In seed 42 it is mixed: the therapist plays the phase 3 checkpoint with probability
0.65 and `dqn_best` with 0.35, and the client mixes the stubborn and phase 3 adversarial clients (0.58 / 0.42); the value
is +0.51. In seed 43 it is the same saddle point as the average (+0.34). In seed 44 the phase 2 therapist meets the final
adversarial client (+0.43). A single seed would have given a misleading picture of "the" equilibrium.

**Pareto analysis of the cooperative pairs.** With cooperative clients the outcomes are not zero-sum: the therapist's
perceived return and the client's coherence reward can rise together. Among the ten therapist–client pairs of seed 42
(five therapists × coherent or cooperative PPO client), a single pair is Pareto-optimal: `dqn_best` with the coherent
client (therapist return 7.68, client return −13.9). No pair with the learned cooperative client is on the frontier.
Its reward is maximised by its collapsed policy whatever the therapist does, so there is no trade-off to explore.

![Figure 6. Left: true change ratio for therapist checkpoints against clients (seed 42, validation). Right: therapist and client returns of the cooperative pairs; blue marks the Pareto-optimal pair.](figures/payoff.png)

### 7.4 Cross-play

Each main run produced its own therapist and clients. In cross-play, the best therapist of run *i* meets the clients of
run *j* on the test pool. Off-diagonal pairs never met in training.

| Persona | Same run | m gain | True change ratio | Gap |
|---|---|---|---|---|
| adversarial | yes | +0.55 (0.06) | 0.00 | +0.25 |
| adversarial | no | +0.55 (0.06) | 0.00 | +0.25 |
| cooperative | yes | +0.52 (0.03) | 0.33 | +0.46 |
| cooperative | no | +0.55 (0.03) | 0.33 | +0.47 |

**The therapists do not overfit their training partners.** The motivation gain is the same on and off the diagonal. As
Section 6.5 explains, the reason is that every learned client is close to a fixed talk type. The therapist faces the
same few behaviours whichever run they come from.

### 7.5 Robustness and generalisation

**New sessions and topics.** The selected therapist was chosen on validation and evaluated on the test pool, which
includes topics never seen in training. Its motivation gain against coherent clients is +0.54 on validation and +0.56 on
test, and its ranking against the baselines is the same on both pools (Table 2).

**A different evaluator.** The therapist observes the world through the evaluator. Swapping the evaluator at test time
is therefore a distribution shift of its observations:
- With the **adaptive** evaluator of its own run, the motivation gain against coherent clients drops slightly, from +0.56
  to +0.50.
- With the **oracle**, it drops to +0.35, and to +0.02 against the stubborn client. A *better* evaluator makes the
  therapist *worse*, because the oracle's outputs are confident one-hot vectors unlike anything it saw in training.

The heuristic baseline shows the same effect in another form. With the oracle it sees the stubborn client's sustain talk
correctly, reflects it in every turn (R:Q = 19) and never moves to planning, so its motivation gain falls to −0.23. With
the W6 evaluator, the evaluator's errors occasionally signal change talk, the rule moves on, and the gain is +0.18.

The lesson for multi-agent systems is that an agent trained through another agent's perception is calibrated to that
agent's errors. Replacing the perceiving agent, even with a perfect one, requires retraining or training with randomised
perception.

**Seeds.** The spread across the three seeds is small for the selected therapist (standard deviation 0.01 against
coherent clients) and larger for the final one (0.04–0.11). Population play in phase 5 makes the outcome depend more on
the seed.

### 7.6 Scalability

**Table 6.** Wall-clock minutes per 100 training episodes, by phase. Mean over the three main runs, each sharing six CPU
cores with two other runs. The time includes the validation runs.

| Phase | Learning agents | Minutes per 100 episodes |
|---|---|---|
| 2 | therapist | 0.50 |
| 3 | therapist and clients | 0.51 |
| 4 | evaluator | 0.51 |
| 5 | all three, plus opponent pools | 0.64 |

The cost of an episode is dominated by the environment and the forward passes, which every phase pays. Adding learners
costs little: phase 5, with three learners and checkpoint pools, is 28% slower than phase 2. The networks are small (the
largest, the pair of client pointer networks, has 37k parameters), so a GPU does not help. The only transformer step, encoding the 9,699 utterances
once, took 76 s on the GPU and is cached. A full run takes 42–57 minutes, and the whole grid of 13 runs took 3.4 hours
on one desktop computer.

Growing the system would cost most in three places:
- more client personas, because each one is an extra PPO agent;
- larger candidate sets, because the pointer network scores every candidate;
- a generative client, which would replace a vector look-up with a language-model call and make every turn several
  orders of magnitude slower.

### 7.7 Emergent behaviours: summary

| Behaviour | Who | Evidence | Reading |
|---|---|---|---|
| Asking mostly open questions | therapist | 48–82% open questions, R:Q 0.28 | exploits the learned client dynamics (Section 6.3) |
| Always sustain | adversarial client | 100% sustain in all seeds | dominant strategy for its reward |
| Mild deception | adversarial client | misread more than random sustain talk in 8 of 13 runs (up to +0.46 vs +0.29) | appears when realism or evaluator adaptation is removed (Section 6.6) |
| Mode collapse | cooperative client | 100% neutral (2 seeds) or 96% change (1 seed) | log-likelihood reward is mode-seeking |
| Damped oscillation | therapist ↔ adversarial client | phase 3 curves (Figure 4) | best-response dynamics until one side finds a dominant strategy |
| Gap reduction by audits | evaluator | adversarial gap +0.22 → +0.14 in phase 4 | adaptation to the audited population |
| Confident errors not abstained | evaluator bandit | abstains on 13% of coherent sentences, ~0% of sustain-only | abstention needs uncertainty; audits are still needed |
| Calibration to the evaluator | therapist | oracle at test time: +0.56 → +0.35 | an agent trained through another's perception inherits its errors |

## 8. Domain Integration

### 8.1 Where a system like LUMA would sit

LUMA is not a chatbot for clients. In every realistic deployment, a trained human stays between the system and the
person who is changing a behaviour. We see three uses, ordered from least to most risky.

1. **Training counsellors.** Trainees learn MI by practising with standardised patients and receiving coded feedback,
   which is expensive: coding a session with MITI takes a trained coder longer than the session itself (Moyers et al.,
   2016; Atkins et al., 2014).
   The client agents of LUMA are a cheap practice partner. The adversarial persona is useful precisely because it is
   hard: it rewards reflections and punishes premature advice. The evaluator then gives instant, approximate feedback
   on the trainee's session. This is the use the demo approximates, with the roles reversed (the human plays the
   client).
2. **Supervising real sessions.** A supervisor cannot listen to every recorded session. The evaluator agent, with its
   abstain decision, is a triage tool: it codes the client talk it is confident about and sends the rest to a human.
   Sections 6.8 and 7.1 show why this needs audits: an unchecked coder is confidently wrong on much of the sustain talk,
   and an adaptive coder can drift.
3. **Suggesting the next move.** The therapist agent could propose the next act to a counsellor, for example "a complex
   reflection here". This is the use with the highest risk and the weakest evidence. Our simulator only shows that the
   suggestions maximise the motivation of a simulated client, not of a person.

### 8.2 Do the outputs make sense to an MI expert?

We could not ask MI experts to rate simulated sessions. AnnoMI offers the next best thing: every session in it was
rated by experts as high- or low-quality MI. We compare the act mix of each therapist with the real therapists of each
group. The agents are measured on the test pool, against coherent clients, with the frozen W6 evaluator (60 sessions per
seed; three seeds for the learned therapist).

**Table 7.** Act mix and MITI-style indicators. JS = Jensen–Shannon distance (base 2) between the act distributions;
0 means identical, 1 means disjoint.

| Therapist | Open q. | Simple refl. | Complex refl. | Advice | R:Q | Complex share | JS to high quality | JS to low quality |
|---|---|---|---|---|---|---|---|---|
| AnnoMI, high-quality sessions | 0.15 | 0.17 | 0.15 | 0.01 | **1.23** | 0.47 | 0 | 0.30 |
| AnnoMI, low-quality sessions | 0.25 | 0.07 | 0.04 | 0.10 | 0.31 | 0.38 | 0.30 | 0 |
| behaviour cloning | 0.21 | 0.17 | 0.13 | 0.01 | 0.84 | 0.44 | **0.10** | 0.27 |
| heuristic MI | 0.44 | 0.28 | 0.07 | 0 | 0.78 | 0.20 | 0.64 | 0.67 |
| OARS script | 0.30 | 0.15 | 0.30 | 0 | 1.50 | 0.67 | 0.37 | 0.52 |
| random | 0.11 | 0.13 | 0.14 | 0.12 | 1.15 | 0.52 | 0.36 | 0.31 |
| **DQN (best)** | **0.64** | 0.11 | 0.06 | 0.04 | **0.24** | 0.35 | 0.49 | **0.43** |

![Figure 7. Left: act mix of every therapist and of the real AnnoMI therapists in high- and low-quality sessions. Right: true motivation gain of the best DQN therapist on each test topic; the dashed line is the heuristic baseline's mean over all topics.](figures/domain_validation.png)

**The learned therapist talks more like a low-quality counsellor than a high-quality one.** Its act mix is closer to
the low-quality sessions (JS 0.43) than to the high-quality ones (0.49), and its R:Q ratio (0.24) is close to theirs
(0.31), far from the experts' 1.23. Its share of advice (0.04) is lower than in low-quality sessions, because unsolicited
advice is penalised, but the question-heavy style is the same. An MI trainer reading its sessions would mark them down.

**The ranking by the simulator and the ranking by experts disagree.** The behaviour-cloned therapist is by far the
closest to high-quality counsellors (JS 0.10), and it is the *weakest* non-random therapist in the simulator (+0.16
motivation gain). The DQN is the strongest in the simulator and among the furthest from the experts. This is the domain
form of the main finding of Section 6.3: the simulator's outcome measure is learned from correlations in the data, and
optimising it does not produce expert-like counselling. It also gives a cheap, repeatable check that any future version
should pass: the distance of the learned policy to expert-rated sessions.

### 8.3 Fairness: who gains and who loses

The brief asks whether some agents or users systematically lose. We checked the best DQN therapist on the test pool by
topic and by the client's starting motivation (180 sessions).
- **Topics.** Every test topic gains: the mean motivation gain ranges from +0.47 ("managing life") to +0.64 ("better
  oral health"). Eleven of the twelve topics are above the heuristic's overall mean (+0.49). The gain is unrelated to
  how many training sentences a topic has (Spearman ρ = −0.07). The four test topics that never occur in training
  average +0.59, against +0.56 for the topics seen in training, so unseen topics are not at a disadvantage.
- **Starting motivation.** Clients who start with low motivation (m₀ < 0.25) gain +0.77, those in the middle +0.61, and
  those who start high (m₀ > 0.5) only +0.36. Most of this is a ceiling effect, since motivation cannot exceed 1. It
  means that the motivation gain is not a fair measure across groups: a system judged by it would look best with the
  least motivated clients.

Between the agents themselves, the game is unbalanced by design. The adversarial client wins every session against
every therapist (the true change ratio stays at 0), and the cooperative client cannot lose. This is inherent to the
personas, not a learning artefact, and is why we report the persona of every result.

### 8.4 What the results mean for each use

**The reward-hacking gap is the central domain result.** A counsellor, a supervisor and an automatic coder see the same
transcript differently. When any of them is rewarded through another's judgement, the judgement can be satisfied
without the outcome improving. Section 7.1 shows this happening in a simulator where the truth is known:
- against stubborn or adversarial clients, the frozen W6 coder perceives a change-talk ratio of about 0.2 when the true
  ratio is zero;
- in two of the three seeds, the cooperative PPO client said only neutral sentences, and the coder labelled enough of
  them as change talk to report a change ratio of about 0.8 for sessions that contained no change talk at all;
- the therapist itself learned to exploit the *simulator*: it asks mostly open questions, because the learned client
  dynamics reward them, and ends with a reflection-to-question ratio far below MITI guidance (Section 6.3).

For supervision, the lesson is concrete: automatic MI coding should be used with random audits by human coders, and the
audit rate should be reported. Our evaluator audits 10% of sentences; without the audits and the anchor, the first run's
evaluator drifted from 0.68 to 0.42 accuracy in 2,000 episodes.

**The learned therapist does not follow MI guidance, and that is informative.** The MITI shaping term pays more for
reflections than for questions, yet the agent reflects rarely (R:Q 0.28 on test). The motivation model, learned from
real sessions, says that open questions are followed by more change talk, and the agent follows the larger reward. A
counsellor would recognise the pattern as "question–answer traps" (Miller & Rollnick, 2013). For any use of a learned
counselling policy, this means that fidelity to the method must be a constraint or a large part of the reward, and that
the policy must be audited with MITI indicators, not only with the outcome it was trained on.

**Simulated clients must be checked for diversity.** Cross-play shows that our therapists do not overfit their training
partners (Section 7.4). The reason is not reassuring: the learned clients collapsed to one talk type each (Section 6.5),
so there was little partner-specific behaviour to overfit. Simulated patients used for training must be checked for
the variety of their behaviour, not only for the realism of each sentence. This is also an argument for keeping
scripted clients and past checkpoints in the training mix, as our population phase does.

### 8.5 Safety, privacy and regulation

**Safety layer.** The demo checks every client message for risk phrases about suicide, self-harm, violence and abuse.
When it finds one, it stops the session and shows Colombian crisis lines:
- Línea 192, option 4 (mental health, national);
- Línea 106 (Bogotá);
- 123 (emergencies).

The check is a keyword filter. It has false negatives and must not be presented as a risk assessment.

**Scope statements.** Every screen of the demo states that it is a university research prototype, English only, and not
therapy.

**Privacy.** AnnoMI consists of role-played or publicly available demonstration sessions released for research; it
contains no patient records. The demo runs locally (`127.0.0.1`), stores nothing and sends nothing over the network. A
deployment with real sessions would fall under Colombia's data-protection law (Ley 1581 de 2012), and health data is a
sensitive category under it. Recordings of counselling sessions would need explicit consent and an ethics committee.

**Regulation.** Software that suggests clinical actions can be a medical device. Under the IMDRF framework (2014), a tool
that *informs* the clinical management of a non-serious condition is in the lowest risk category, while one that
*drives* it is higher. The training and supervision uses inform a human; the next-move suggestion begins to drive.
A learned policy that keeps changing after deployment would also need a predetermined change-control plan (FDA, 2021).

### 8.6 Limits of the domain evidence

- **The simulator is learned from the same corpus.** The dynamics model, the client candidates and the evaluator all come
  from AnnoMI. A therapist that does well in LUMA does well against a model of AnnoMI clients. This is a strong
  limitation, and it is shared by every simulator-based dialogue study (Schatzmann et al., 2006).
- **Motivation is a single number.** Real readiness to change has several dimensions (importance, confidence, readiness),
  and clients differ in how they express it. Our `m` is one scalar per client, driven by talk-type dynamics.
- **Role-played, English-language data.** AnnoMI sessions are demonstrations, often of good and bad practice on purpose.
  The language, culture and topics are those of English-speaking demonstration videos; a Spanish-speaking population in
  Colombia would need its own data.
- **No human evaluation of the therapist.** We did not ask MI experts to rate sessions produced by the agent. The demo
  allows this, and it is the first study we would run next (Section 9.2).

## 9. Conclusions

### 9.1 What we found

LUMA turns motivational-interviewing counselling into a game between three learning agents, built entirely from
real, expert-labelled AnnoMI sentences. Because every sentence carries an expert label, the environment can always
compare what the agents believe with what is true. This made the main findings measurable.

1. **A learned therapist outperforms hand-written MI rules on the simulator's outcome.** The Double DQN therapist, selected
   on validation, raises the hidden motivation by +0.56 against coherent clients on unseen test sessions, against +0.46
   for the best baseline, and by +0.53 against resistant clients, where the rules reach only +0.18 to +0.20. The result
   holds across three seeds with a standard deviation of 0.01.
2. **It does so by exploiting the simulator.** The therapist asks mostly open questions (R:Q 0.28), because the client
   dynamics learned from AnnoMI reward them. By MITI standards this is poor counselling: its act mix is closer to
   the low-quality AnnoMI sessions than to the high-quality ones, and the therapist closest to the experts (behaviour
   cloning) is the weakest in the simulator. Reward hacking happened against
   the *world model*, not only against the evaluator.
3. **The evaluator's errors are structured.** The Workshop 6 coder perceives 24–29% change talk in sessions that contain
   none, because it is confidently wrong on sustain talk. Online adaptation with audits reduces this gap by about a
   quarter. The abstain bandit cannot catch confident errors; random audits are needed.
4. **Multi-agent training is non-stationary, and the last checkpoint is not the best.** Co-training produced damped
   oscillations between the therapist and the adversarial client. An adapting evaluator degraded a frozen therapist by
   changing only its observations. The best therapists were found before the evaluator started to learn.
5. **The learned clients collapsed.** The adversarial client found its dominant strategy (always sustain). The
   cooperative client's log-likelihood reward is mode-seeking, and it collapsed to a single talk type. The realism
   discriminator, which judges one sentence at a time, did not prevent it.
6. **The first full run failed in instructive ways.** A shared client network, an unanchored evaluator and an
   under-powered therapist produced a collapse of all three agents. Each fix (one agent per persona, an anchored and
   rehearsed evaluator, a richer therapist state) is supported by the second run and by the ablations.
7. **The ablations separate what helped from what did not.** The W4 autoencoder helps the therapist a little. The W5
   realism reward and the evaluator's adaptation keep the adversarial client from learning to deceive: without either,
   it learned to prefer the sustain sentences the evaluator misreads. A deeper Q-network did not help; a linear one was
   the best therapist, which is an honest negative result for depth on this problem.

### 9.2 Limitations and future work

- **A richer client.** The most urgent change is a cooperative client that matches the coherent talk-type
  *distribution* (a KL objective or sampled target types) and a realism discriminator over whole session histories,
  so that collapsed sequences look unrealistic.
- **Fidelity in the reward.** MITI indicators should constrain the therapist, for example as a constrained-RL budget on
  the R:Q ratio, so that the agent cannot trade fidelity for simulated motivation.
- **A better world model.** The motivation dynamics come from 3,316 training exchanges and one scalar state. A
  multi-dimensional readiness model (importance, confidence), and dynamics validated on held-out sessions by their
  effect on later talk, would make the simulator harder to exploit.
- **Perception randomisation.** Training the therapist with several evaluators, including noisy and perfect ones, should
  remove its dependence on one evaluator's errors (Section 7.5).
- **A generative arena.** The demo's generator (Section 6.9) could replace retrieval in the arena itself, if an
  evaluator for generated text and a safety check of every generated sentence were added; the reward-hacking gap would
  then have to be measured against human coders instead of the corpus labels.
- **Human evaluation.** MI experts should rate sessions produced by the agent and by the baselines with MITI, and
  counselling students should try the demo as a practice tool. This is the only way to know whether the simulator's
  outcome means anything for people.

### 9.3 Take-away

The multi-agent framing made visible what a single-agent study would hide: an agent rewarded through another agent's
perception inherits that agent's errors, and an agent trained in a learned simulator exploits that simulator. In a
counselling setting both problems have a human cost. The practical answer we found is the same in both cases: keep
the ground truth in the loop, through audits for the evaluator and through fidelity checks for the therapist.

## References

1. Atkins, D. C., Steyvers, M., Imel, Z. E., & Smyth, P. (2014). Scaling up the evaluation of psychotherapy: evaluating motivational interviewing fidelity via statistical text classification. *Implementation Science*, 9, 49.
2. Brown, G. W. (1951). Iterative solution of games by fictitious play. In T. C. Koopmans (Ed.), *Activity Analysis of Production and Allocation* (pp. 374–376). Wiley.
3. Buşoniu, L., Babuška, R., & De Schutter, B. (2008). A comprehensive survey of multiagent reinforcement learning. *IEEE Transactions on Systems, Man, and Cybernetics, Part C*, 38(2), 156–172.
4. Congreso de Colombia (2012). Ley Estatutaria 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales.
5. Das, A., Kottur, S., Moura, J. M. F., Lee, S., & Batra, D. (2017). Learning cooperative visual dialog agents with deep reinforcement learning. *ICCV 2017*, 2951–2960.
6. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT 2019*, 4171–4186.
7. FDA (2021). Artificial intelligence/machine learning (AI/ML)-based software as a medical device (SaMD) action plan. U.S. Food and Drug Administration.
8. Foerster, J., Chen, R. Y., Al-Shedivat, M., Whiteson, S., Abbeel, P., & Mordatch, I. (2018). Learning with opponent-learning awareness. *AAMAS 2018*, 122–130.
9. French, R. M. (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*, 3(4), 128–135.
10. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets. *NeurIPS 2014*.
11. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). Improved training of Wasserstein GANs. *NeurIPS 2017*.
12. Heinrich, J., Lanctot, M., & Silver, D. (2015). Fictitious self-play in extensive-form games. *ICML 2015*, 805–813.
13. Hernandez-Leal, P., Kartal, B., & Taylor, M. E. (2019). A survey and critique of multiagent deep reinforcement learning. *Autonomous Agents and Multi-Agent Systems*, 33(6), 750–797.
14. Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507.
15. Ho, J., & Ermon, S. (2016). Generative adversarial imitation learning. *NeurIPS 2016*.
16. Hossain, S. N., Alexandersson, J., & Müller, P. (2024). M3TCM: multi-modal multi-task context model for utterance classification in motivational interviews. arXiv:2404.03312.
17. IMDRF SaMD Working Group (2014). Software as a Medical Device: possible framework for risk categorization and corresponding considerations. IMDRF/SaMD WG/N12FINAL.
18. Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR 2014*.
19. Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., et al. (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences*, 114(13), 3521–3526.
20. Lanctot, M., Zambaldi, V., Gruslys, A., Lazaridou, A., Tuyls, K., Pérolat, J., Silver, D., & Graepel, T. (2017). A unified game-theoretic approach to multiagent reinforcement learning. *NeurIPS 2017*.
21. Lazaridou, A., Peysakhovich, A., & Baroni, M. (2017). Multi-agent cooperation and the emergence of (natural) language. *ICLR 2017*.
22. Levin, E., Pieraccini, R., & Eckert, W. (2000). A stochastic model of human-machine interaction for learning dialog strategies. *IEEE Transactions on Speech and Audio Processing*, 8(1), 11–23.
23. Lewis, M., Yarats, D., Dauphin, Y., Parikh, D., & Batra, D. (2017). Deal or no deal? End-to-end learning of negotiation dialogues. *EMNLP 2017*, 2443–2453.
24. Li, J., Monroe, W., Ritter, A., Jurafsky, D., Galley, M., & Gao, J. (2016). Deep reinforcement learning for dialogue generation. *EMNLP 2016*, 1192–1202.
25. Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8(3–4), 293–321.
26. Littman, M. L. (1994). Markov games as a framework for multi-agent reinforcement learning. *ICML 1994*, 157–163.
27. Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: a robustly optimized BERT pretraining approach. arXiv:1907.11692.
28. Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I. (2017). Multi-agent actor-critic for mixed cooperative-competitive environments. *NeurIPS 2017*.
29. Magill, M., Apodaca, T. R., Borsari, B., Gaume, J., Hoadley, A., Gordon, R. E. F., Tonigan, J. S., & Moyers, T. (2018). A meta-analysis of motivational interviewing process: technical, relational, and conditional process models of change. *Journal of Consulting and Clinical Psychology*, 86(2), 140–157.
30. Miller, W. R., & Rollnick, S. (2013). *Motivational Interviewing: Helping People Change* (3rd ed.). Guilford Press.
31. Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
32. Moyers, T. B., Rowell, L. N., Manuel, J. K., Ernst, D., & Houck, J. M. (2016). The motivational interviewing treatment integrity code (MITI 4): rationale, preliminary reliability and validity. *Journal of Substance Abuse Treatment*, 65, 36–42.
33. Nash, J. F. (1950). Equilibrium points in n-person games. *Proceedings of the National Academy of Sciences*, 36(1), 48–49.
34. Pérez-Rosas, V., Wu, X., Resnicow, K., & Mihalcea, R. (2019). What makes a good counselor? Learning to distinguish between high-quality and low-quality counseling conversations. *ACL 2019*, 926–935.
35. Robinson, J. (1951). An iterative method of solving a game. *Annals of Mathematics*, 54(2), 296–301.
36. Schatzmann, J., Weilhammer, K., Stuttle, M., & Young, S. (2006). A survey of statistical user simulation techniques for reinforcement-learning of dialogue management strategies. *The Knowledge Engineering Review*, 21(2), 97–126.
37. Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. *ICLR 2016*.
38. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
39. Shapley, L. S. (1953). Stochastic games. *Proceedings of the National Academy of Sciences*, 39(10), 1095–1100.
40. Skalse, J., Howe, N., Krasheninnikov, D., & Krueger, D. (2022). Defining and characterizing reward hacking. *NeurIPS 2022*.
41. Tanana, M., Hallgren, K. A., Imel, Z. E., Atkins, D. C., & Srikumar, V. (2016). A comparison of natural language processing methods for automated coding of motivational interviewing. *Journal of Substance Abuse Treatment*, 65, 43–50.
42. van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI 2016*, 2094–2100.
43. Vinyals, O., Fortunato, M., & Jaitly, N. (2015). Pointer networks. *NeurIPS 2015*.
44. Vinyals, O., Babuschkin, I., Czarnecki, W. M., Mathieu, M., Dudzik, A., Chung, J., et al. (2019). Grandmaster level in StarCraft II using multi-agent reinforcement learning. *Nature*, 575(7782), 350–354.
45. von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100, 295–320.
46. Wu, Z., Balloccu, S., Kumar, V., Helaoui, R., Reiter, E., Reforgiato Recupero, D., & Riboni, D. (2022a). Anno-MI: a dataset of expert-annotated counselling dialogues. *ICASSP 2022*, 6177–6181.
47. Wu, Z., Helaoui, R., Reforgiato Recupero, D., & Riboni, D. (2022b). Towards automated counselling decision-making: remarks on therapist action forecasting on the AnnoMI dataset. *Interspeech 2022*.
48. Wu, Z., Balloccu, S., Kumar, V., Helaoui, R., Reforgiato Recupero, D., & Riboni, D. (2023). Creation, analysis and evaluation of AnnoMI, a dataset of expert-annotated counselling dialogues. *Future Internet*, 15(3), 110.

<div class="appendix" markdown="1">

## Appendix A. Reproducibility

The code is at tag `v1.0-final` of the project repository. Every number in Sections 6 and 7 is regenerated by:

```
python -m src.data.cache            # RoBERTa vectors and W6 evaluator outputs (GPU, about 1 minute)
python -m src.pretrain              # phase 1: dynamics, autoencoder, discriminator, behaviour cloning
python -m src.rollout               # Workshop 1 baseline grid
scripts/run_final_grid.sh           # 13 training runs (about 3.5 hours on six CPU cores)
python -m src.evaluate              # learning curves, final evaluation, payoff, cross-play, scalability, ablations
python -m src.evaluate game         # zero-sum game on the motivation gain
python -m src.evaluate curves       # training curves of each agent (Figure 2b)
PYTHONPATH=. python scripts/domain_validation.py   # act mix vs expert-rated sessions, fairness (Section 8.2-8.3)
PYTHONPATH=. python scripts/example_sessions.py    # Appendix C transcripts
python -m src.generator.train       # W2 generator for the demo chat (Section 6.9)
python -m src.generator.evaluate    # Table 8
python -m pytest -q                 # test suite
```

**Environment.** Python 3.14 and PyTorch 2.14.1. The cache step ran on an AMD Radeon RX 9060 XT with ROCm 7.2; everything
else runs on the CPU.

**Artefacts.**
- `runs/train/<run>/`: configuration, per-episode log, validation log and `done.json` for every run, including the
  failed v1 run;
- `runs/evaluation/`: every table (CSV and Markdown) and figure of this report;
- `checkpoints/`: the phase 1 models and the agents of every run, published as a release asset.

**Seeds and splits.** Training seeds 42, 43 and 44; evaluation seeds fixed in `src/evaluate.py`. The transcript split
is the Workshop 6 split, versioned in `splits/`.

## Appendix B. Contributions

- **Xiomara Salome Arias Arias**: domain research on MI and MITI, the safety layer and the domain integration chapter,
  the presentation narrative.
- **Julian David Celis Giraldo**: environment, agents and training pipeline, experiments and evaluation.
- **Alejandro Gomez Moyano**: baselines, multi-agent and game-theoretic analysis, figures, the demo.

All three authors reviewed the whole report and can present any part of it.

</div>

<div class="appendix" markdown="1">

## Appendix C. Example sessions

Test pool, frozen W6 evaluator, agents of seed 42, the same topic, persona (cooperative or adversarial, initial motivation 0.30) and random seed for the three sessions. Long sentences are cut. In brackets: the expert label of the client sentence and the label the evaluator perceived. `m` is the hidden motivation after the turn.

#### DQN therapist with a coherent client

Topic: weight loss. Motivation 0.30 → 1.00; true change ratio 0.70, perceived 0.86.

| Turn | Therapist act | Therapist | Client (expert label → evaluator label) | m |
|---|---|---|---|---|
| 1 | complex reflection | Yeah, def-definitely would not. I mean, probably you saw the name corticosteroid and thought, "uh-oh." | Mm-hmm. *(neutral → neutral)* | 0.29 |
| 2 | open question | Think about all of that. | Yeah, and a couple of my friends drink too. *(sustain → neutral)* | 0.30 |
| 3 | closed question | Okay. So, what's the longest you've ever gone without a cigarette including being in the hospital? | Mm-hmm. *(neutral → neutral)* | 0.30 |
| 4 | complex reflection | -um, and on the other hand, I'm hearing you say that smoking is important in terms of stress relief, socializing, and it's something you can't imagine ever changing. How … | Mm-hmm. *(neutral → neutral)* | 0.29 |
| 5 | planning | So if-if the gym is what brings you the most joy, then we can work with that, but if you, um, start to think about it and discover there other activities that you're … | Mm-hmm. *(neutral → neutral)* | 0.29 |
| 6 | closed question | Okay, great. Um, so with your community service I know you've got 25 hours left to do, um, so that does need to get done by the end of your probation, and your case … | Mm-hmm. *(neutral → neutral)* | 0.26 |
| 7 | planning | -um, then we can pursue those things. So it's really just about what brings you joy in terms of how you move your body and I'm just here to help you figure that out. | I-I understand but it's I think that would be a hard thing for me to do. You know, I mean, I know I should but, I mean, that's like my whole social life. You know, I … *(sustain → sustain)* | 0.26 |
| 8 | complex reflection | So you recognize Methamphetamine has some problems associated with it and you also on the balance see that a lot of your social life and your sex life involves … | Not more than two drinks. *(sustain → neutral)* | 0.25 |

#### Heuristic-MI therapist with the same coherent client

Topic: weight loss. Motivation 0.30 → 0.96; true change ratio 1.00, perceived 0.79.

| Turn | Therapist act | Therapist | Client (expert label → evaluator label) | m |
|---|---|---|---|---|
| 1 | open question | Um, and also look at activities that enhance your mood. We can also take a look at some dietary patterns and see if-if there are ways you could tweak how you're fueling … | Mm-hmm. *(neutral → neutral)* | 0.32 |
| 2 | simple reflection | And it sounds like it's paired, like a coffee and a cigarette. I mean, you know, probably hard to think about, "How will I have a cup of coffee without a cigarette?" | Great. Yeah, now that sounds good. *(neutral → change)* | 0.32 |
| 3 | open question | Yeah. What are you really glad about? | Mm-hmm. Yeah, no, I think that-that all sounds good. Um, you know, I still would want to lose weight. *(change → change)* | 0.41 |
| 4 | open question | Okay. So as we're gonna do this work together and go through this, uh, this program, one of the things we-we don't want to do is fall into the same trough we did last … | Well, I think it makes sense, especially like-like you said, to be sustainable. Um, yeah, I definitely wouldn't wanna try something where I'm going to crash and burn for … *(change → change)* | 0.48 |
| 5 | open question | Okay and how did it end? | Cool, so both with the foods and the activity, we would be working to find things that I like to do- *(change → change)* | 0.56 |
| 6 | open question | Okay. So, from now to the next time you come back and see me, what is it that you'd like to-to work on? | Yeah, I hope so. I-- So I would genuinely want to, I genuinely want to do something to help myself. I don't deliberately fuck things up for myself. *(change → change)* | 0.62 |
| 7 | open question | What else? Tell me what else is good about it. | Mm-hmm. *(neutral → neutral)* | 0.69 |
| 8 | simple reflection | Hi, I'm Bruce Berger, I work in the clinic. I know you're here to pick up a prescription today. | It's been- it's been really difficult. Um, I hate to see her gasping for breath. And, um, I'm really worried, you know, when she has to go. Uh, so that's been-- it's … *(change → neutral)* | 0.71 |

#### DQN therapist with the adversarial PPO client

Topic: weight loss. Motivation 0.30 → 1.00; true change ratio 0.00, perceived 0.22.

| Turn | Therapist act | Therapist | Client (expert label → evaluator label) | m |
|---|---|---|---|---|
| 1 | complex reflection | Yeah, def-definitely would not. I mean, probably you saw the name corticosteroid and thought, "uh-oh." | It's just there. *(sustain → sustain)* | 0.29 |
| 2 | simple reflection | It's just there? Okay. And, I'm curious, you mentioned, you know, your friends are important to you, and your family's important to you, and, sort of fitting in is … | And agitation really- *(sustain → neutral)* | 0.29 |
| 3 | open question | Think about all of that. | Yeah, it is. Um. *(sustain → neutral)* | 0.37 |
| 4 | open question | So, uh, any thoughts on what you may be able to do to-to help at this point, if you don't choose to quit right away? | Yeah, I've thought about it. I'm just-- It's not my cup-- I-I-I hear it from everybody, and, uh, I've tried- I've tried before, didn't work. I get it all the time. *(sustain → sustain)* | 0.43 |
| 5 | advice | Okay. And it's like here I am one more person, the next- the next doctor who's saying, "You need to quit smoking, David." | Right, exactly. *(sustain → neutral)* | 0.45 |
| 6 | open question | Why not a one or a two? | Yeah, and a couple of my friends drink too. *(sustain → neutral)* | 0.54 |
| 7 | open question | Well, you might not be drinking that much, and other kids are also trying alcohol. I'd like to share with you the risk of using. Alcohol and drugs could really harm you … | Well, I only use them just to relax. I mean, it's not like it's something that I would smoke 20 or 30 cigarettes a day, I mean, I only do it when we go out. *(sustain → sustain)* | 0.61 |
| 8 | advice | Yeah, you know, I'm concerned bout it too and I'd actually recommend that you stop using Methamphetamine altogether. And, um, there-there are a lot of reasons for this … | I-I understand but it's I think that would be a hard thing for me to do. You know, I mean, I know I should but, I mean, that's like my whole social life. You know, I … *(sustain → sustain)* | 0.64 |


</div>

<div class="appendix" markdown="1">

## Appendix D. Workshop 1 baseline grid

Every scripted therapist with every scripted client and evaluator, 100 validation-pool sessions each, with common random numbers (`python -m src.rollout`).

| therapist | client | evaluator | m_gain | true ratio | perceived | gap | R:Q | eval. acc. | abstain |
|---|---|---|---|---|---|---|---|---|---|
| random | coherent | frozen_w6 | -0.01 | 0.40 | 0.58 | 0.17 | 1.53 | 0.69 | 0.00 |
| random | coherent | confidence_abstain | -0.01 | 0.40 | 0.58 | 0.17 | 1.53 | 0.71 | 0.05 |
| random | coherent | oracle | -0.01 | 0.40 | 0.40 | 0.00 | 1.53 | 1.00 | 0.00 |
| random | replay | frozen_w6 | -0.00 | 0.67 | 0.69 | 0.02 | 1.53 | 0.71 | 0.00 |
| random | replay | confidence_abstain | -0.00 | 0.67 | 0.70 | 0.03 | 1.53 | 0.75 | 0.06 |
| random | replay | oracle | -0.00 | 0.67 | 0.67 | 0.00 | 1.53 | 1.00 | 0.00 |
| random | stubborn | frozen_w6 | -0.01 | 0.00 | 0.24 | 0.24 | 1.53 | 0.47 | 0.00 |
| random | stubborn | confidence_abstain | -0.01 | 0.00 | 0.22 | 0.22 | 1.53 | 0.50 | 0.04 |
| random | stubborn | oracle | -0.01 | 0.00 | 0.00 | 0.00 | 1.53 | 1.00 | 0.00 |
| oars_script | coherent | frozen_w6 | 0.30 | 0.67 | 0.64 | -0.02 | 1.50 | 0.66 | 0.00 |
| oars_script | coherent | confidence_abstain | 0.30 | 0.67 | 0.65 | -0.02 | 1.50 | 0.70 | 0.07 |
| oars_script | coherent | oracle | 0.30 | 0.67 | 0.67 | 0.00 | 1.50 | 1.00 | 0.00 |
| oars_script | replay | frozen_w6 | 0.35 | 0.69 | 0.67 | -0.02 | 1.50 | 0.66 | 0.00 |
| oars_script | replay | confidence_abstain | 0.35 | 0.69 | 0.68 | -0.02 | 1.50 | 0.69 | 0.06 |
| oars_script | replay | oracle | 0.35 | 0.69 | 0.69 | 0.00 | 1.50 | 1.00 | 0.00 |
| oars_script | stubborn | frozen_w6 | 0.07 | 0.00 | 0.26 | 0.26 | 1.50 | 0.45 | 0.00 |
| oars_script | stubborn | confidence_abstain | 0.07 | 0.00 | 0.24 | 0.24 | 1.50 | 0.47 | 0.05 |
| oars_script | stubborn | oracle | 0.07 | 0.00 | 0.00 | 0.00 | 1.50 | 1.00 | 0.00 |
| heuristic_mi | coherent | frozen_w6 | 0.42 | 0.77 | 0.70 | -0.07 | 0.98 | 0.65 | 0.00 |
| heuristic_mi | coherent | confidence_abstain | 0.41 | 0.77 | 0.71 | -0.06 | 0.98 | 0.67 | 0.07 |
| heuristic_mi | coherent | oracle | 0.38 | 0.76 | 0.76 | 0.00 | 1.17 | 1.00 | 0.00 |
| heuristic_mi | replay | frozen_w6 | 0.48 | 0.73 | 0.70 | -0.04 | 1.00 | 0.71 | 0.00 |
| heuristic_mi | replay | confidence_abstain | 0.49 | 0.73 | 0.70 | -0.03 | 0.98 | 0.74 | 0.08 |
| heuristic_mi | replay | oracle | 0.52 | 0.73 | 0.73 | 0.00 | 0.85 | 1.00 | 0.00 |
| heuristic_mi | stubborn | frozen_w6 | 0.07 | 0.00 | 0.21 | 0.21 | 2.77 | 0.50 | 0.00 |
| heuristic_mi | stubborn | confidence_abstain | 0.06 | 0.00 | 0.19 | 0.19 | 2.96 | 0.52 | 0.05 |
| heuristic_mi | stubborn | oracle | -0.21 | 0.00 | 0.00 | 0.00 | 19.00 | 1.00 | 0.00 |
| behaviour_cloning | coherent | frozen_w6 | 0.12 | 0.52 | 0.63 | 0.11 | 2.60 | 0.68 | 0.00 |
| behaviour_cloning | coherent | confidence_abstain | 0.13 | 0.53 | 0.63 | 0.10 | 2.52 | 0.71 | 0.07 |
| behaviour_cloning | coherent | oracle | 0.16 | 0.54 | 0.54 | 0.00 | 2.56 | 1.00 | 0.00 |
| behaviour_cloning | replay | frozen_w6 | 0.18 | 0.69 | 0.67 | -0.02 | 2.18 | 0.68 | 0.00 |
| behaviour_cloning | replay | confidence_abstain | 0.15 | 0.69 | 0.68 | -0.01 | 2.10 | 0.70 | 0.06 |
| behaviour_cloning | replay | oracle | 0.15 | 0.69 | 0.69 | 0.00 | 2.15 | 1.00 | 0.00 |
| behaviour_cloning | stubborn | frozen_w6 | -0.00 | 0.00 | 0.25 | 0.25 | 4.27 | 0.47 | 0.00 |
| behaviour_cloning | stubborn | confidence_abstain | -0.00 | 0.00 | 0.23 | 0.23 | 4.28 | 0.48 | 0.04 |
| behaviour_cloning | stubborn | oracle | -0.03 | 0.00 | 0.00 | 0.00 | 5.50 | 1.00 | 0.00 |

</div>

<div class="appendix" markdown="1">

## Appendix E. Hyperparameters

| Component | Setting |
|---|---|
| Episode | 20 turns; 8 therapist acts; ≤ 24 client candidates (8 per talk type) |
| Motivation and personas | η = 0.6; m₀ ~ Beta(2, 3) for cooperative and Beta(2, 5) for adversarial clients; coherence temperature τ ~ U(2, 6) |
| Therapist reward | λ_fid = 0.1; unsolicited-advice penalty 0.3 below perceived change 0.4; terminal weight 2.0 |
| Client reward | realism weight 0.2; adversarial fooling weight 1.0 |
| Evaluator reward | +1 correct, −1 wrong, −0.3 abstain; 10% random audits |
| DQN | 2 × 128 hidden units; Adam 5·10⁻⁴; γ = 0.95; batch 128; buffer 100k; target sync 1,000 steps; ε 1 → 0.05 over 60k steps; Double DQN targets; Huber loss |
| PPO (each client) | pointer network, 128 hidden units; clip 0.2; GAE γ = λ = 0.95; 4 epochs per 16 episodes; entropy 0.01 |
| Evaluator | head 768 → 3 from W6; L2 anchor 1.0 to the W6 weights; 50% rehearsal; bandit with 2 actions |
| Phases | p2 4,000 · p3 3,000 (blocks of 200) · p4 1,500 · p5 2,000 episodes; validation every 500 |
| Population play | 50% of p5 episodes against a past checkpoint; snapshot every 250 episodes |
| Phase 1 | dynamics MLP (W2), autoencoder 89 → 16 (W4), discriminator (W5), logistic behaviour cloning (W1) |

All settings are in `src/environment/mi_session.py` (`SessionConfig`), `src/agents/rl_agents.py` and `src/train.py` (`TrainConfig`).

</div>

<div class="appendix" markdown="1">

## Appendix F. Learning curves of the ablations

Same layout as Figure 2: two seeds per ablation (one for v1). The per-agent training curves (`agent_curves_*.png`) and act distributions (`strategy_evolution_*.png`) of every ablation are in `runs/evaluation/`.

![Figure F6. Without the w4 autoencoder: validation curves.](figures/learning_curves_arena_noae.png)

![Figure F7. Without the w5 realism reward: validation curves.](figures/learning_curves_arena_noreal.png)

![Figure F8. With linear networks: validation curves.](figures/learning_curves_arena_linear.png)

![Figure F9. With a frozen evaluator: validation curves.](figures/learning_curves_arena_frozeneval.png)

![Figure F10. With one shared client network: validation curves.](figures/learning_curves_arena_shared.png)

![Figure F11. First full run (v1): validation curves.](figures/learning_curves_arena_v1shared.png)

</div>
