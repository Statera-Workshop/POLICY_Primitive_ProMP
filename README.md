# POLICY_Primitive_ProMP

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `control.action_policy` |
| Learning paradigm (method) | imitation |
| weights_origin | workshop (trained here) |
| evidence_level | smoke (fitted here) |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | fitted on the normal training data (no gradient training) |
| Data | synthetic reaching demonstrations / simulated pendulum (code/robot.py) |
| Verdict | **pass** - below the mean-trajectory reference |
| Metric | test trajectory RMSE = **0.0247** (reference: chance / trivial baseline = 0.1717) |
| Compute | 0.0 GPU-h on one RTX 4090, seed 777 |


## Notes

ProMP (Paraschos et al. 2013): 20 Gaussian basis functions per dimension, Gaussian over weights from the demos (ridge 1e-6), conditioned on the start and goal via-points (Gaussian conditioning, sigma 1e-4); prediction = conditioned mean; 40 train / 20 test synthetic reaching demos (100 steps); seed 777

## Method and Workshop deviations

See the docstring at the top of `code/robot.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/robot.py --model promp
python - <<'EOF'
import json; print(json.load(open("runs/rp_promp/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
