# Zero-sum game on the true motivation gain (therapist maximises, resistant client minimises)

                   stubborn  ppo_p3_adv  ppo_final_adv
random                0.003      -0.008         -0.013
oars_script           0.068       0.069          0.066
behaviour_cloning     0.024       0.054         -0.001
heuristic_mi          0.084       0.122          0.123
dqn_p2                0.327       0.411          0.308
dqn_p3                0.345       0.344          0.259
dqn_best              0.430       0.459          0.454
dqn_final             0.264       0.288          0.215

Therapist mixed strategy: dqn_best 1.00

Client mixed strategy: stubborn 1.00

Game value: 0.430

Per run:
- arena_s42: value 0.508; therapist dqn_p3 0.65, dqn_best 0.35; client stubborn 0.58, ppo_p3_adv 0.42
- arena_s43: value 0.337; therapist dqn_best 1.00; client stubborn 1.00
- arena_s44: value 0.428; therapist dqn_p2 1.00; client ppo_final_adv 1.00
