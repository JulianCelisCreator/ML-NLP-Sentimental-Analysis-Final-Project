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
