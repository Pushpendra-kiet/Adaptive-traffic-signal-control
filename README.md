# RS-DQN: Robust, sensor-aware reinforcement-learning signal control (v4)

Re-implementation of "Traffic Management With Reduced Waiting Time In Urban Environment" (PES-HMM-DL).
Pure NumPy: **no GPU, no SUMO, no PyTorch**. Runs on an i7-13th-gen H laptop.

## What is in this version
Only baselines and one proposed model are kept.

| Name | Role |
|---|---|
| Fixed-time, Actuated, Max-pressure (GA-tuned) | rule-based baselines |
| `dqn` | plain Double-DQN |
| `dqn_stack` | DQN + 4-step frame stack (strong baseline) |
| `pes_paper` | **previous work** (HMM belief + HMM-informed PER) |
| `stack_health`, `stack_rand` | ablations of the new contribution |
| `rs_dqn` | **proposed: RS-DQN** |

### New contribution (RS-DQN)
1. **Sensor-health channel**: age of the last valid queue reading and inflow-missing flags are added to the input, so the agent knows how much to trust its sensors.
2. **Randomised sensor-degradation training**: every training episode draws noise, drop-out and detector hit-rate at random (noise sd 0-3, drop-out 0-0.3, hit-rate 0.6-1.0).
3. **Deployment-time EV pre-emption shield** (`+evp` rows): the rule-based pre-emption wrapper applied on top of any learned controller.

Motivation from earlier runs: the HMM belief did not help beyond frame stacking, was fragile when detector hit-rate shifted, and learned controllers were much worse than rule-based pre-emption for emergency vehicles. RS-DQN targets those two weaknesses.

## Setup
```bash
cd pes_hmm_dl
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Smoke test (about 5-10 min)
```bash
python scripts/run_all.py --profile smoke --workers 4 --variants main --results results/smoke
```
Check that `results/smoke/tables` and `results/smoke/figures` are filled. Numbers from this run are meaningless.

## 2. Main run
Optional shortcut: if you still have the v3 `results` folder, reuse what is unchanged. Create `results/v4/runs` and copy into it `hmm.npz`, `hmm_eval.json`, and the `dqn_seed*.npz`, `dqn_stack_seed*.npz`, `pes_paper_seed*.npz` files. These three agents reproduce exactly under this code. The pipeline is resumable and skips existing files, so only the 30 new runs (3 variants x 10 seeds) are trained. Do not reuse old `eval_all.csv` or `robust.csv` (they were produced by the old environment and lack the new rows). Delete them if copied.

```bash
python scripts/run_all.py --profile full --workers 14 --variants main --results results/v4
```
Estimated 2-3 hours for training plus evaluation (not measured at full scale; the sandbox timings suggest about 30-40 min per 400-episode wave of 14 parallel runs). If interrupted, rerun the same command; finished stages and runs are skipped.

Stages can be run alone: `--stages train`, `--stages eval,robust`, `--stages analyze,figures`.

## 3. Optional: tune RL hyperparameters with the GA
```bash
python scripts/tune_rl.py --workers 14
python scripts/run_all.py --profile full --workers 14 --variants main --results results/v4_tuned --rl-hparams results/tune/best_rl.json
```
Use a NEW results folder for this.

## 4. Reading the output (`results/v4`)
- `tables/table_wait_by_scenario.csv|tex`: waiting time per scenario (mean +- sd over trained agents).
- `tables/table_ablation_stats.csv`: pairwise comparisons (RS-DQN vs stack, vs previous work, each component), Welch test, bootstrap CI, Holm correction, Cohen's d. The unit of analysis is the trained agent (seed), not the episode.
- `tables/table_robustness_stats.csv`: RS-DQN vs baselines at every degradation level. Levels beyond the training range are extrapolation.
- `tables/table_ev.csv`: emergency-vehicle wait with and without the shield.
- `tables/table_vs_rule_based.csv`, `table_pooled_relative.csv`, `table_hmm_accuracy.csv`.
- `figures/fig1..fig10` (PNG + PDF).

## 5. Success criteria (decide before looking at results)
- RS-DQN beats `dqn_stack` under the combined degradation levels 1-2 with Holm-adjusted p < 0.05.
- RS-DQN is not significantly worse than `dqn_stack` with clean sensors.
- The shield brings EV wait close to the rule-based pre-emption value.

If these fail, report it as a negative result; do not tune until they pass.

## Honest limitations
- Mesoscopic 2x2 simulator, not SUMO or real data. Reviewers will ask for a SUMO or real-network validation.
- Domain randomisation and extra inputs are known techniques; the novelty is their application and systematic evaluation for degraded-sensor traffic signal control, which is moderate. The benefit is untested at full scale (the smoke run is too small to show anything).
- The EV shield is rule-based, so its benefit comes from the rule, not from learning.

## Layout
`pesrl/` library (env, agents, HMM, replay, GA, stats, analysis, plots); `scripts/run_all.py` pipeline; `scripts/tune_rl.py` RL GA; `scripts/benchmark.py` latency and speed.
