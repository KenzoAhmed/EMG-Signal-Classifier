# Controller testbench (BioPatRec replay, 20 subjects)

Model per subject trained on repetitions 1-2; repetition 3 replayed as a 60 s session (open, grasp, relax ...). See sim/evaluate_controller.py for the metric definitions.

## Mean over subjects

| pipeline | grip reached | grip kept at rest | open reached | time to grip | unintended moves/min |
|---|---|---|---|---|---|
| A. direct, no vote (old plan) | 75.0 | 1.0 | 80.0 | 1.06 | 11.28 |
| B. direct, vote 3 | 79.0 | 1.0 | 80.0 | 1.1 | 12.84 |
| C. grip state machine, vote 3 | 78.0 | 78.0 | 85.0 | 1.24 | 3.36 |
| D. state machine, vote 3, reject < 0.90 | 74.0 | 74.0 | 85.0 | 1.37 | 2.88 |
| E. state machine, vote 3, reject < 0.99 | 73.0 | 73.0 | 90.0 | 1.5 | 2.28 |

## Worst subject (min for %, max for time and unintended moves)

| pipeline | grip reached | grip kept at rest | open reached | time to grip | unintended moves/min |
|---|---|---|---|---|---|
| A. direct, no vote (old plan) | 40.0 | 0.0 | 0.0 | 1.55 | 40.8 |
| B. direct, vote 3 | 40.0 | 0.0 | 0.0 | 1.53 | 33.6 |
| C. grip state machine, vote 3 | 20.0 | 20.0 | 0.0 | 1.95 | 26.4 |
| D. state machine, vote 3, reject < 0.90 | 20.0 | 20.0 | 0.0 | 2.3 | 19.2 |
| E. state machine, vote 3, reject < 0.99 | 20.0 | 20.0 | 0.0 | 2.05 | 21.6 |
