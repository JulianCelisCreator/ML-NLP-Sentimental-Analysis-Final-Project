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
