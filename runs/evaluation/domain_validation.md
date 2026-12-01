# Domain validation

## Act mix and MITI indicators (test pool, coherent clients, frozen W6 evaluator)

                                open_question  closed_question  simple_reflection  complex_reflection  information  advice  planning  other    R:Q  complex share of reflections  open share of questions  open questions  JS distance to high-quality  JS distance to low-quality
source                                                                                                                                                                                                                                                                            
AnnoMI high-quality therapists          0.152            0.113              0.173               0.152        0.061   0.011     0.010  0.328  1.227                         0.467                    0.574           0.152                        0.000                       0.295
AnnoMI low-quality therapists           0.245            0.127              0.070               0.043        0.111   0.104     0.020  0.279  0.305                         0.380                    0.659           0.245                        0.295                       0.000
random                                  0.114            0.122              0.131               0.142        0.118   0.121     0.128  0.124  1.151                         0.520                    0.482           0.114                        0.356                       0.313
OARS script                             0.300            0.000              0.150               0.300        0.000   0.000     0.000  0.250  1.500                         0.667                    1.000           0.300                        0.371                       0.522
behaviour cloning                       0.212            0.147              0.169               0.132        0.069   0.008     0.008  0.256  0.840                         0.440                    0.591           0.212                        0.097                       0.274
heuristic MI                            0.444            0.000              0.276               0.069        0.000   0.000     0.211  0.000  0.777                         0.200                    1.000           0.444                        0.641                       0.668
DQN (best)                              0.644            0.046              0.109               0.059        0.013   0.040     0.027  0.061  0.244                         0.351                    0.933           0.644                        0.493                       0.428

## Best DQN by test topic

                                               sessions  m_gain  true_change_ratio
topic                                                                             
managing life                                        14   0.467              0.867
asthma management                                    16   0.499              0.844
reducing drug use                                    19   0.516              0.798
reducing alcohol consumption                         17   0.521              0.937
taking medicine / following medical procedure        18   0.563              0.844
weight loss                                          11   0.567              0.835
smoking cessation                                    14   0.580              0.884
more exercise / increasing activity                  21   0.599              0.935
compliance with rules                                18   0.603              0.874
completion of community service                      11   0.617              0.940
anxiety management                                    9   0.631              0.946
better oral health                                   12   0.637              0.839

## Best DQN by starting motivation

              sessions  m_gain
start                         
low (< 0.25)        42   0.773
medium              77   0.610
high (> 0.5)        61   0.357

Heuristic MI, mean over all test sessions: m gain 0.494
