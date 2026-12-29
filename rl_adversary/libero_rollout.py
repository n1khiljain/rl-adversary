"""Run one π0.5 episode in a LIBERO scene.

This is the basic step everything else builds on: the baseline eval (step 1),
the adversary's reward (step 2) and the expert check (step 3) all call
`run_episode`. The logic matches openpi's examples/libero/main.py on purpose
(image flips, state layout, replanning every 5 steps, 10 settle steps) so the
baseline numbers here should match openpi's published ones.

Runs inside the LIBERO client env (Python 3.8). Keep the syntax 3.8-compatible.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import time
from typing import Any, Callable, Dict, List, Optional, Protocol

import numpy as np

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # the resolution the training data was rendered at
NUM_STEPS_WAIT = 10  # objects drop at reset, so wait for them to settle
POLICY_IMAGE_SIZE = 224
REPLAN_STEPS = 5

# Per-suite step budgets, from openpi (longest training demo plus some slack).
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


class Policy(Protocol):
    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]: ...


@dataclasses.dataclass
class EpisodeResult:
    success: bool
    steps: int  # policy steps taken, not counting the settle steps
    num_inferences: int
    mean_infer_s: float
    error: Optional[str] = None
    frames: Optional[List[np.ndarray]] = None  # agentview frames as the policy saw them


def make_env(task, resolution: int = LIBERO_ENV_RESOLUTION, seed: int = 7):
    """Build the offscreen LIBERO env for a benchmark task. Returns (env, language)."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl), camera_heights=resolution, camera_widths=resolution
    )
    # The seed changes object positions even when a fixed init state is set
    # afterwards, so keep it identical to openpi's eval.
    env.seed(seed)
    return env, task.language


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite's quat2axisangle, (x, y, z, w) quaternion in."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_policy_input(obs: Dict[str, np.ndarray], prompt: str) -> Dict[str, Any]:
    """Turn a LIBERO observation into the dict openpi's LIBERO policy expects."""
    from openpi_client import image_tools

    # Training images were flipped 180 degrees, so flip ours the same way.
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE)
    )
    wrist = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist, POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE)
    )
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    )
    return {
        "observation/image": img,
        "observation/wrist_image": wrist,
        "observation/state": state,
        "prompt": str(prompt),
    }


def run_episode(
    env,
    policy: Policy,
    prompt: str,
    max_steps: int,
    init_state: Optional[np.ndarray] = None,
    scene_hook: Optional[Callable[[Any], None]] = None,
    record_frames: bool = False,
) -> EpisodeResult:
    """Reset the env, optionally set a fixed initial state, and run the policy.

    scene_hook(env) runs after the reset and init state are applied, before the
    settle steps. Step 2 uses it to apply the adversary's scene changes. It is
    unused in the baseline.
    """
    env.reset()
    obs = env.set_init_state(init_state) if init_state is not None else env.reset()
    if scene_hook is not None:
        scene_hook(env)

    for _ in range(NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    frames: List[np.ndarray] = []
    action_plan: List[np.ndarray] = []
    infer_times: List[float] = []
    success, steps, error = False, 0, None

    try:
        while steps < max_steps:
            element = obs_to_policy_input(obs, prompt)
            if record_frames:
                frames.append(element["observation/image"])
            if not action_plan:
                t0 = time.perf_counter()
                chunk = policy.infer(element)["actions"]
                infer_times.append(time.perf_counter() - t0)
                if len(chunk) < REPLAN_STEPS:
                    raise RuntimeError(
                        "policy returned %d actions, need %d" % (len(chunk), REPLAN_STEPS)
                    )
                action_plan = list(chunk[:REPLAN_STEPS])
            action = np.asarray(action_plan.pop(0))
            obs, _, done, _ = env.step(action.tolist())
            steps += 1
            if done:
                success = True
                break
    except Exception as e:  # keep the eval going; the error is recorded
        error = "%s: %s" % (type(e).__name__, e)

    return EpisodeResult(
        success=success,
        steps=steps,
        num_inferences=len(infer_times),
        mean_infer_s=float(np.mean(infer_times)) if infer_times else 0.0,
        error=error,
        frames=frames if record_frames else None,
    )
