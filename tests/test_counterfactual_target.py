"""``Counterfactual`` of scripts/advanced/train_act_match.py: only the held block's target decides the action chunk."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
ROOT = Path(__file__).resolve().parents[1]
L, CLOSE, RELEASE = 1500, (300, 800, 1200), (600, 1100, 1450)


@pytest.fixture()
def module():
    spec = importlib.util.spec_from_file_location("train_act_match", ROOT / "scripts/advanced/train_act_match.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _make(module, tmp_path, decouple, share):
    """6 episodes; the arm command of joint 0 after closing on block b is 10 * (box of b)."""
    bins = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0]])
    rows = []
    for e, t in enumerate(bins.tolist()):
        a = np.zeros((L, 8), dtype=np.float32)
        a[:, 7] = 1
        for b in range(3):
            a[CLOSE[b] + 1 : RELEASE[b] + 1, 7] = -1
            a[CLOSE[b] + 220 : RELEASE[b], 0] = 10 * t[b]
        rows += [dict(episode_index=e, frame_index=f, **{"observation.state": np.zeros(18, dtype=np.float32), "action": a[f]})
                 for f in range(L)]
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(tmp_path / "data/chunk-000/file-000.parquet")
    cf = module.Counterfactual(str(tmp_path), bins, decouple, share, {"mean": np.zeros(8), "std": np.ones(8)})
    return cf, bins


def _batch(cf, bins, e, f):
    rows = torch.nn.functional.one_hot(bins[e], 3).float()[None]
    return torch.tensor([e * L + f]), rows, cf.action[e, f : f + 50][None].clone()


def test_chunk_follows_the_new_target_of_the_held_block(module, tmp_path):
    cf, bins = _make(module, tmp_path, 0.0, 1.0)
    assert tuple(cf.close) == CLOSE and tuple(cf.release) == RELEASE
    torch.manual_seed(0)
    seen = set()
    for _ in range(40):
        idx, rows, act = _batch(cf, bins, 0, CLOSE[1] + 195)
        new_rows, new_act = cf(idx, rows, act)
        box = int(new_rows[0, 1].argmax())
        seen.add(box)
        assert new_act[0, -1, 0].item() == pytest.approx(10 * box, abs=1e-4)
        assert torch.equal(new_act[0, 0], act[0, 0])  # starts at the current command
        assert torch.equal(new_rows[0, [0, 2]], rows[0, [0, 2]])
        assert torch.equal(new_act[..., 7], act[..., 7])
    assert seen == {0, 1, 2}


def test_unchanged_outside_the_carry_window(module, tmp_path):
    cf, bins = _make(module, tmp_path, 0.0, 1.0)
    for f in (0, CLOSE[0], CLOSE[0] + 201, RELEASE[1] - 10, RELEASE[2] + 1):
        idx, rows, act = _batch(cf, bins, 3, f)
        new_rows, new_act = cf(idx, rows, act)
        assert torch.equal(new_rows, rows) and torch.equal(new_act, act)


def test_decouple_keeps_the_held_block(module, tmp_path):
    cf, bins = _make(module, tmp_path, 1.0, 0.0)
    shared = 0
    for f, held in ((10, 0), (RELEASE[0], 1), (RELEASE[1] + 5, 2)):
        for _ in range(30):
            idx, rows, act = _batch(cf, bins, 4, f)
            new_rows, new_act = cf(idx, rows, act)
            assert torch.equal(new_rows[0, held], rows[0, held]) and torch.equal(new_act, act)
            shared += len(set(new_rows[0].argmax(-1).tolist())) < 3
    assert shared > 30
