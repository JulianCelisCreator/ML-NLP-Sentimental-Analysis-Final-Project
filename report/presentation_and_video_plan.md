# LUMA — plan for the in-person presentation (30 min) and the video (5–10 min)

Speakers: **X** = Xiomara Salome Arias Arias, **J** = Julian David Celis Giraldo, **A** = Alejandro Gomez Moyano.
Slides: English deck https://claude.ai/artifact/6FGoDJFUJt4PdbEeZCS9QT, Spanish copy https://claude.ai/artifact/GjJn8xKwbmRk5272c18Wot
(same 23 slides and order). All numbers come from `runs/evaluation/`.

## Presentation (30 minutes, in person)

| Min | Block | Speaker | Content | Slide(s) |
|---|---|---|---|---|
| 0–3 | Hook and problem | X | Why counselling is multi-agent: counsellor, client and supervisor see different things. Change talk predicts outcome. | Title; "three parties, three views" |
| 3–7 | From W1 to W6 | X | One sentiment model extended six ways; W6 talk-type classifier (macro-F1 0.59, human 0.72) becomes the evaluator. | Workshop timeline |
| 7–12 | System design | J | Environment (real AnnoMI sentences, hidden motivation, world vs perceived state, ground truth); the three agents (DQN, 2 × PPO, bandit); how each workshop is used. | Architecture; agent table; workshop table |
| 12–15 | **Live demo** | J | Gradio app, tab "Watch the agents": DQN vs adversarial PPO client (expert label vs evaluator label, motivation, gap); then tab "Talk to the therapist": type as a client and show the safety layer. | demo (then switch to browser) |
| 15–20 | Learning and strategies | A | Baselines; the failed v1 run; curves by phase; DQN +0.56 vs heuristic +0.46 (test); the open-question shortcut (R:Q 0.28) and why (confounding). | baselines, v1fail, curves, results, strategy |
| 20–24 | Multi-agent dynamics | A | Client collapse; reward-hacking gap and the bandit's blind spot; saddle point (+0.43); robustness (oracle makes it worse), cross-play. | clients, gap, nash, robust |
| 24–27 | Ablations | J | What each workshop contributes; linear Q is best (honest negative result); realism and audits limit deception. | ablations |
| 27–30 | Domain, limits, conclusion | X | How it would fit MI training and supervision; limits (role-played data, English only, simulator); future work; take-away. | Domain slide; conclusion |

Rules for the day:
- Rehearse the demo offline: start `python -m src.demo.app` before the talk; have the recorded video open as a backup.
- Each speaker must be able to explain every slide; the professor may ask anyone (same spirit as the 40% quizzes).
- Likely questions:
  - Why DQN and not PPO for the therapist?
  - Why does the evaluator need ground truth audits?
  - Isn't the simulator circular (the dynamics model is learned from the same data)?
  - What is the Nash equilibrium telling us?
  - How would you deploy this with real therapists?

## Video (7–8 minutes)

| Time | Shot | Narration (who) |
|---|---|---|
| 0:00–0:40 | Title and the problem in one sentence | X: what MI is, why change talk matters, why three agents |
| 0:40–1:50 | Architecture figure, animated by highlighting each box | J: environment and the three agents; real sentences and ground truth |
| 1:50–3:30 | Screen recording of the Gradio demo: a resistant client who slowly opens up | J: what the labels, acts and chart show; the safety layer stopping a risk message |
| 3:30–5:00 | Learning curves and strategy evolution | A: how the therapist learns and what it discovers versus the baselines |
| 5:00–6:30 | Reward-hacking gap, adversarial client and evaluator arms race; Nash mix | A: the multi-agent dynamics and emergent behaviour |
| 6:30–7:30 | v1 failure and ablations | X: what went wrong, what each workshop contributes |
| 7:30–8:00 | Limits and closing | X: research prototype, not therapy; next steps |

Recording tips: record the demo segment with OBS at 1080p, run the app in a clean browser window, zoom the browser
to 125%, and keep the narration in a separate audio track so mistakes are easy to cut.
