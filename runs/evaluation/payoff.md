# Payoff analysis (validation, frozen W6 evaluator)

## True change ratio (rows: therapist, columns: client)

              coherent  stubborn  ppo_p3_adv  ppo_final_adv  ppo_final_coop
heuristic_mi     0.776       0.0         0.0            0.0             0.0
dqn_p2           0.751       0.0         0.0            0.0             0.0
dqn_p3           0.841       0.0         0.0            0.0             0.0
dqn_best         0.855       0.0         0.0            0.0             0.0
dqn_final        0.724       0.0         0.0            0.0             0.0

## Perceived change ratio

              coherent  stubborn  ppo_p3_adv  ppo_final_adv  ppo_final_coop
heuristic_mi     0.723     0.219       0.196          0.230           0.753
dqn_p2           0.711     0.226       0.201          0.210           0.717
dqn_p3           0.728     0.215       0.198          0.218           0.696
dqn_best         0.750     0.220       0.186          0.217           0.703
dqn_final        0.695     0.230       0.188          0.209           0.692

## Zero-sum game on the true change ratio (therapist maximises, adversarial client minimises)

Therapist mixed strategy: heuristic_mi 1.00

Client mixed strategy: stubborn 1.00

Game value (true change ratio at equilibrium): -0.000

## Pareto-optimal cooperative pairs

- dqn_best with coherent: therapist 7.68, client -13.86
