"""Check simulator/utils/rollout_diag.py against a mock scene (no Isaac Sim needed).

Run on the Colab VM by notebook 03_fetch, before the diagnostics are relied on in a 10-minute-per-episode
rollout:  .venv-sim/bin/python experiments/groot_toy_blocks/test_rollout_diag.py <out dir>
"""

import json
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages/simulator/src/simulator/utils"))
from rollout_diag import RolloutDiagnostics  # noqa: E402

N = 2


class D:
    pass


def obj(pos):
    o = D()
    o.data = D()
    o.data.root_pos_w = pos
    o.data.root_quat_w = torch.tensor([[1.0, 0, 0, 0]] * N)
    return o


def main(out_dir: Path) -> None:
    robot = D()
    robot.data = D()
    robot.data.joint_pos = torch.zeros(N, 9)
    robot.data.body_pos_w = torch.zeros(N, 5, 3)
    robot.find_bodies = lambda name: ([3], [name])
    scene = {
        "robot": robot,
        "storage_box": obj(torch.tensor([[1.0, 0, 0]] * N)),
        "green_block": obj(torch.tensor([[0.0, 0, 0.02]] * N)),
        "blue_block": obj(torch.tensor([[0.0, 0.2, 0.02]] * N)),
        "red_block": obj(torch.tensor([[0.0, -0.2, 0.02]] * N)),
    }
    env = D()
    env.scene, env.step_dt = scene, 1 / 60
    cfg = D()
    cfg.tracked_object_names = ["green_block", "blue_block", "red_block"]
    cfg.terminations = D()
    cfg.terminations.success = D()
    cfg.terminations.success.params = {"storage_box_cfg": types.SimpleNamespace(name="storage_box"),
                                       "x_range": (-0.14, 0.13), "y_range": (-0.09, 0.09), "z_range": (0, 0.11)}
    out_dir.mkdir(parents=True, exist_ok=True)
    d = RolloutDiagnostics(env, cfg, ["wrist", "front"], out_dir / "mock.jsonl")
    d.start_round(0, N)
    done = torch.zeros(N, dtype=torch.bool)
    for t in range(600):  # env 0 lifts green and puts it in the box, then stops moving; env 1 idles
        g = scene["green_block"].data.root_pos_w
        g[0] = torch.tensor([t / 300, 0, 0.02 + 0.1 * min(1, t / 100)]) if t < 300 else torch.tensor([1.0, 0, 0.03])
        robot.data.body_pos_w[0, 3] = g[0] + 0.01
        robot.data.joint_pos[0, 0] = t * 0.01 if t < 400 else 4.0
        obs = {k: torch.randint(0, 255, (N, 480, 640, 3), dtype=torch.uint8) for k in ("wrist", "front")}
        a = torch.zeros(N, 8)
        a[:, -1] = 1 if (t // 100) % 2 == 0 else -1
        done[1] = t >= 500
        d.observe(obs, a, done)
    res = d.end_round(torch.tensor([False, False]))
    print(json.dumps(res, indent=1)[:1200])
    g0, g1 = res[0]["blocks"]["green_block"], res[1]["blocks"]["green_block"]
    assert g0["in_box_at_end"] and g0["max_lift_m"] > 0.09 and g0["min_hand_dist_m"] < 0.02, g0
    assert g0["first_in_box_s"] is not None and 4.9 < g0["first_in_box_s"] < 5.1, g0
    assert not g1["in_box_at_end"] and g1["max_lift_m"] == 0.0, g1
    assert res[0]["blocks_in_box_at_end"] == 1 and res[0]["gripper_sign_changes"] == 5, res[0]
    assert 3.0 < res[0]["still_at_end_s"] < 3.5 and abs(res[1]["duration_s"] - 500 / 60) < 0.02, res
    import av

    with av.open(str(out_dir / res[0]["video"])) as c:
        s = c.streams.video[0]
        n = sum(1 for _ in c.decode(video=0))
        print("video", s.codec_context.name, s.width, s.height, n, "frames")
        assert (s.width, s.height) == (640, 240) and n == 100
    print("rollout_diag OK")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/diag_test"))
