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
