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
