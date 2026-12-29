"""Step 1: baseline success rate of π0.5 on a LIBERO suite, no changes to the scenes.

Needs a running openpi policy server (scripts/serve_policy.py --env LIBERO).
Writes one JSON line per episode to <out>/episodes.jsonl and skips episodes
already there, so a Colab disconnect only loses the episode in progress.

    python scripts/eval_baseline.py --suite libero_object --trials 50 --out results/baseline_object
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rl_adversary import libero_rollout as lr  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--trials", type=int, default=50, help="episodes per task (LIBERO has 50 fixed init states)")
    p.add_argument("--tasks", type=str, default=None, help="comma-separated task ids; default all")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="results/baseline")
    p.add_argument("--videos", type=int, default=1, help="videos to save per task per outcome")
    args = p.parse_args()

    from libero.libero import benchmark
    from openpi_client import websocket_client_policy

    out = pathlib.Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    log_path = out / "episodes.jsonl"

    done = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task_id"], r["episode"]))
        logging.info("resuming: %d episodes already logged", len(done))

    suite = benchmark.get_benchmark_dict()[args.suite]()
    max_steps = lr.MAX_STEPS[args.suite]
    task_ids = [int(t) for t in args.tasks.split(",")] if args.tasks else list(range(suite.n_tasks))

    np.random.seed(args.seed)
    policy = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    logging.info("server metadata: %s", policy.get_server_metadata())

    for task_id in task_ids:
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        env, prompt = lr.make_env(task, seed=args.seed)
        saved = defaultdict(int)
        for outcome in ("success", "failure"):  # count videos from earlier runs
            saved[outcome] = len(list((out / "videos").glob("task%02d_*_%s.mp4" % (task_id, outcome))))
        for ep in range(args.trials):
            if (task_id, ep) in done:
                continue
            t0 = time.time()
            want_video = saved["success"] < args.videos or saved["failure"] < args.videos
            res = lr.run_episode(
                env, policy, prompt, max_steps,
                init_state=init_states[ep % len(init_states)],
                record_frames=want_video,
            )
            outcome = "success" if res.success else "failure"
            if res.frames and saved[outcome] < args.videos:
                import imageio

                name = "task%02d_ep%02d_%s.mp4" % (task_id, ep, outcome)
                imageio.mimwrite(out / "videos" / name, res.frames, fps=10)
                saved[outcome] += 1
            rec = {
                "suite": args.suite, "task_id": task_id, "episode": ep, "prompt": prompt,
                "success": res.success, "steps": res.steps,
                "num_inferences": res.num_inferences, "mean_infer_s": round(res.mean_infer_s, 4),
                "wall_s": round(time.time() - t0, 2), "error": res.error,
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logging.info("task %d ep %d: %s (%d steps, %.1fs)", task_id, ep, outcome, res.steps, rec["wall_s"])
        env.close()

    summarize(log_path, out / "summary.json")


def summarize(log_path: pathlib.Path, summary_path: pathlib.Path) -> None:
    rows = [json.loads(l) for l in log_path.read_text().splitlines()]
    per_task = defaultdict(list)
    prompts = {}
    for r in rows:
        per_task[r["task_id"]].append(r["success"])
        prompts[r["task_id"]] = r["prompt"]
    summary = {
        "overall_success": float(np.mean([r["success"] for r in rows])),
        "episodes": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "per_task": {
            str(t): {"prompt": prompts[t], "success": float(np.mean(v)), "n": len(v)}
            for t, v in sorted(per_task.items())
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
