<img src="assets/icon.svg" width="64" height="64" alt="">

# RL-adversary

Train an RL adversary that changes LIBERO scenes so that π0.5 fails, counting only failures a scripted expert can still solve (PAIRED-style regret). Then fine-tune π0.5 on expert demos from those scenes and check whether it gets more robust.

| Step | What | Status |
|---|---|---|
| 1 | π0.5 (`pi05_libero`) baseline on LIBERO-Object | code ready, run on Colab |
| 2 | Adversary: contextual bandit over bounded scene parameters (PPO/REINFORCE) | |
| 3 | Solvability check: scripted pick-and-place expert; reward = expert succeeds and π0.5 fails | |
| 4 | LoRA fine-tune on original data plus expert demos from failure scenes; compare against domain randomization | |

## Layout

- `rl_adversary/libero_rollout.py`: `make_env` and `run_episode(env, policy, prompt, max_steps, init_state, scene_hook)`. It runs one π0.5 episode and matches openpi's LIBERO eval exactly. `scene_hook(env)` is where step 2's scene changes go.
- `scripts/eval_baseline.py`: success rate per task over LIBERO's fixed init states. Can resume, writes `episodes.jsonl` and `summary.json`.
- `colab/`: setup, server start and client env scripts for a Colab GPU runtime.
- `notebooks/01_pi05_libero_baseline.ipynb`: step 1, start to finish.

## Step 1: running the baseline

Open `notebooks/01_pi05_libero_baseline.ipynb` in Colab on a GPU runtime (L4 or A100) and run the cells in order. They:

1. Install openpi (JAX, serves π0.5) and a Python 3.8 venv with LIBERO (runs the sim). This follows openpi's LIBERO example without Docker.
2. Start `serve_policy.py --env LIBERO`, which downloads `gs://openpi-assets/checkpoints/pi05_libero`.
3. Run a 2-episode smoke test, then the baseline on all 10 LIBERO-Object tasks. Results are saved to Drive.

Target: openpi reports **98.2%** on LIBERO-Object (10 tasks × 50 episodes). With so little headroom, the adversary's job is to find the scenes that make up the remaining ~2% and to create new ones.

### Running the client elsewhere

```bash
bash colab/setup.sh            # WORK=/some/dir to change the install location
bash colab/start_server.sh
. colab/client_env.sh
python scripts/eval_baseline.py --suite libero_object --trials 50 --out results/baseline_object
```
