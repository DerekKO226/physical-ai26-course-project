"""Color Assignment axis through the store, on synthetic LeRobot v3 layouts (no simulator)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from data_verification import (
    StoreError,
    compare_store,
    format_check,
    format_comparison,
    ingest_dataset,
    load_spec,
    verify_store,
)
from data_verification.dataset import (
    OBJECT_COLOR_KEY_PREFIX,
    OBJECT_COLOR_NAMES,
    OBJECT_POSITION_KEY_PREFIX,
    OBJECT_POSITION_NAMES,
)
from data_verification.rollout_log import (
    OBJECT_COLOR_FACTOR,
    OBJECT_POSITION_FACTOR,
    ROLLOUT_LOG_VERSION,
)

PALETTE = {"red": (0.75, 0.04, 0.04), "green": (0.05, 0.5, 0.06), "blue": (0.04, 0.12, 0.8)}
BLOCKS = ("bridge", "cylinder")
BINS = ("bin_1", "bin_2")

# Two blocks, two bins, three colors: color sets red+green, red+blue, green+blue; green+blue held out.
SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .

spec:axis a cp:ColorAssignmentAxis ; cp:hasRequirement spec:req .
spec:req a cp:ColorAssignmentRequirement ;
    cp:hasTaskObject spec:bridge , spec:cylinder ;
    cp:hasContainer spec:bin_1 , spec:bin_2 ;
    cp:hasPaletteColor spec:red , spec:green , spec:blue ;
    cp:excludesColorSet spec:held ;
    cp:minEpisodesPerObjectColor 1 ;
    cp:minEpisodesPerColorSet 1 .
spec:bridge a cp:TaskObject ; cp:name "bridge" ; cp:phrase "bridge" .
spec:cylinder a cp:TaskObject ; cp:name "cylinder" ; cp:phrase "cylinder" .
spec:bin_1 a cp:TaskObject ; cp:name "bin_1" .
spec:bin_2 a cp:TaskObject ; cp:name "bin_2" .
spec:red a cp:PaletteColor ; cp:colorName "red" ; cp:colorR 0.75 ; cp:colorG 0.04 ; cp:colorB 0.04 .
spec:green a cp:PaletteColor ; cp:colorName "green" ; cp:colorR 0.05 ; cp:colorG 0.50 ; cp:colorB 0.06 .
spec:blue a cp:PaletteColor ; cp:colorName "blue" ; cp:colorR 0.04 ; cp:colorG 0.12 ; cp:colorB 0.80 .
spec:held a cp:ColorSet ; cp:hasPaletteColor spec:green , spec:blue .
"""


def ep(bridge: str, cylinder: str, bins: tuple[str, str], text: str | None = None) -> dict:
    colors = {"bridge": PALETTE[bridge], "cylinder": PALETTE[cylinder], "bin_1": PALETTE[bins[0]], "bin_2": PALETTE[bins[1]]}
    return {"colors": colors, "task": text or f"put the {bridge} bridge into the {bridge} bin and the {cylinder} cylinder into the {cylinder} bin."}


# Every block and bin has every color once; red+green and red+blue are seen; green+blue (held out) is absent.
GOOD = [ep("red", "green", ("green", "red")), ep("green", "red", ("red", "green")), ep("blue", "red", ("blue", "red")),
        ep("red", "blue", ("red", "blue"))]


def write_dataset(root: Path, episodes: list[dict]) -> Path:
    features = {"observation.state": {"dtype": "float32", "shape": [9], "names": None}}
    for b in BLOCKS:
        features[f"{OBJECT_POSITION_KEY_PREFIX}{b}"] = {"dtype": "float32", "shape": [3], "names": OBJECT_POSITION_NAMES}
    for name in (*BLOCKS, *BINS):
        features[f"{OBJECT_COLOR_KEY_PREFIX}{name}"] = {"dtype": "float32", "shape": [3], "names": OBJECT_COLOR_NAMES}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "features": features}))
    tasks = sorted({e["task"] for e in episodes})
    pq.write_table(pa.table({"task_index": list(range(len(tasks))), "__index_level_0__": tasks}), root / "meta" / "tasks.parquet")
    columns: dict[str, list] = {"episode_index": [], "frame_index": [], "task_index": []}
    columns.update({k: [] for k in features if k != "observation.state"})
    for i, e in enumerate(episodes):
        for frame in range(2):
            columns["episode_index"].append(i)
            columns["frame_index"].append(frame)
            columns["task_index"].append(tasks.index(e["task"]))
            for k, b in enumerate(BLOCKS):
                columns[f"{OBJECT_POSITION_KEY_PREFIX}{b}"].append([0.1 * k, 0.1, 0.9])
            for name, rgb in e["colors"].items():
                columns[f"{OBJECT_COLOR_KEY_PREFIX}{name}"].append(list(rgb))
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(columns), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def check(tmp_path: Path, episodes: list[dict], spec_text: str = SPEC):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", episodes), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(spec_text)
    (report,) = verify_store(store, [spec]).checks
    return store, report


def messages(report) -> list[str]:
    return [v.message for v in report.violations]


def test_balanced_dataset_passes_and_counts(tmp_path: Path) -> None:
    _, report = check(tmp_path, GOOD)
    assert report.passed, format_check(report)
    (axis,) = report.axes
    assert axis.axis == "color_assignment"
    cov = axis.coverage[0]
    assert dict(cov.set_counts) == {"green + red": 2, "blue + red": 2}
    assert {name: dict(c) for name, c in cov.object_counts.items()}["bin_1"] == {"green": 1, "red": 2, "blue": 1}
    assert [s.label for s in cov.req.color_sets if s.held_out] == ["blue + green"]


def test_minimum_per_assignment(tmp_path: Path) -> None:
    spec = SPEC.replace("cp:minEpisodesPerColorSet 1 .", "cp:minEpisodesPerColorSet 1 ;\n    cp:minEpisodesPerAssignment 1 .")
    _, report = check(tmp_path, GOOD, spec)  # red+green and red+blue, each in both orders
    assert report.passed, format_check(report)
    _, report = check(tmp_path / "short", GOOD[:3], spec)  # red bridge + blue cylinder is missing
    assert any("Assignment red bridge, blue cylinder has 0 episode(s)" in m for m in messages(report))


def test_unseen_set_and_short_object_color_fail(tmp_path: Path) -> None:
    _, report = check(tmp_path, GOOD[:2])
    found = messages(report)
    assert "Color set blue + red has 0 episode(s); needs at least 1" in found, found
    assert any(m.startswith("'bridge' has too few episodes with some colors") and "blue 0" in m for m in found), found


def test_held_out_set_in_the_dataset_fails(tmp_path: Path) -> None:
    _, report = check(tmp_path, [*GOOD, ep("green", "blue", ("blue", "green"))])
    assert "Held-out color set blue + green appears in 1 episode(s); it must appear in none" in messages(report)


@pytest.mark.parametrize(
    "bad, problem",
    [
        ({**ep("red", "green", ("green", "red")), "colors": {**ep("red", "green", ("green", "red"))["colors"], "bridge": (0.3, 0.3, 0.3)}},
         "color not in the palette: 'bridge' (0.3, 0.3, 0.3)"),
        (ep("red", "red", ("red", "green")), "two task objects have the same color"),
        (ep("red", "green", ("red", "blue")), "the containers' colors (blue, red) are not the objects' colors (green, red)"),
        (ep("red", "green", ("green", "red"), text="put the blue bridge into the blue bin and the green cylinder into the green bin."),
         'the task text does not say "red bridge"'),
    ],
    ids=["unknown color", "same color", "wrong bins", "wrong text"],
)
def test_inconsistent_episode_fails(tmp_path: Path, bad: dict, problem: str) -> None:
    _, report = check(tmp_path, [*GOOD, bad])
    assert f"Episode colors: {problem}" in messages(report), format_check(report)
    (finding,) = [v for v in report.violations if v.message == f"Episode colors: {problem}"]
    assert finding.focus_nodes[0].endswith("/episode/4")


def test_missing_color_column_stops_the_check(tmp_path: Path) -> None:
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", GOOD), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(SPEC.replace('cp:hasContainer spec:bin_1 , spec:bin_2 ;', 'cp:hasContainer spec:bin_1 , spec:bin_9 ;')
                    + 'spec:bin_9 a <http://taica.course/cp/ontology#TaskObject> ; <http://taica.course/cp/ontology#name> "bin_9" .\n')
    (report,) = verify_store(store, [spec]).checks
    assert not report.passed
    assert any("no 'object_color.bin_9' column" in e for e in report.errors), format_check(report)


def test_spec_problems_are_rejected(tmp_path: Path) -> None:
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", GOOD), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(SPEC.replace("cp:minEpisodesPerColorSet 1", 'cp:minEpisodesPerColorSet "TODO"'))
    with pytest.raises(StoreError, match="color assignment requirement: minEpisodesPerColorSet"):
        load_spec(store, spec)
    spec.write_text(SPEC.replace("cp:minEpisodesPerObjectColor 1", "cp:minEpisodesPerObjectColor 0"))
    with pytest.raises(StoreError, match="minEpisodesPerObjectColor must be at least 1"):
        load_spec(store, spec)


def test_malformed_requirement_is_a_violation(tmp_path: Path) -> None:
    text = SPEC.replace("cp:hasContainer spec:bin_1 , spec:bin_2 ;", "cp:hasContainer spec:bin_1 ;")
    text = text.replace("spec:held a cp:ColorSet ; cp:hasPaletteColor spec:green , spec:blue .",
                        "spec:held a cp:ColorSet ; cp:hasPaletteColor spec:green .")
    _, report = check(tmp_path, GOOD, text)
    found = "\n".join(messages(report))
    assert "2 task object(s) but 1 container(s)" in found, found
    assert "held-out color set has 1 color(s)" in found.lower(), found


# ---- Rollout comparison ------------------------------------------------------


def write_log(path: Path, runs: list[tuple[dict | None, str]]) -> Path:
    """runs: (colors by object name or None for a log without colors, status)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "header", "version": ROLLOUT_LOG_VERSION, "eval_file": "eval/x_eval.py", "eval_sha256": "0" * 64, "seed": 1}]
    for i, (colors, status) in enumerate(runs):
        factors = {OBJECT_POSITION_FACTOR: {b: [0.1 * k, 0.1, 0.9] for k, b in enumerate(BLOCKS)}}
        if colors is not None:
            factors[OBJECT_COLOR_FACTOR] = {n: list(rgb) for n, rgb in colors.items()}
        lines.append({"type": "episode", "episode": i, "status": status, "factors": factors})
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def compare(tmp_path: Path, runs, episodes=GOOD):
    store, _ = check(tmp_path, episodes)
    log = write_log(tmp_path / "rollout" / "run.jsonl", runs)
    (result,) = compare_store(store, [tmp_path / "spec.ttl"], [log]).comparisons
    return result


def test_comparison_groups_seen_held_out_and_unknown(tmp_path: Path) -> None:
    runs = [
        (ep("red", "green", ("green", "red"))["colors"], "succeeded"),
        (ep("blue", "red", ("red", "blue"))["colors"], "failed"),
        (ep("green", "blue", ("blue", "green"))["colors"], "failed"),
        ({**ep("red", "green", ("green", "red"))["colors"], "cylinder": (0.3, 0.3, 0.3)}, "succeeded"),
    ]
    result = compare(tmp_path, runs)
    assert result.passed, format_comparison(result)
    (axis,) = [a for a in result.axes if a.axis == "color_assignment"]
    groups = axis.groups[0]
    assert (groups["green + red"].runs, groups["green + red"].successes, groups["green + red"].status) == (1, 1, "seen")
    assert (groups["blue + red"].runs, groups["blue + red"].successes) == (1, 0)
    assert (groups["blue + green"].runs, groups["blue + green"].status) == (1, "held out")
    assert groups["(unknown color)"].runs == 1
    assert axis.run_covered == {0: True, 1: True, 2: False, 3: False}
    found = [f.message for f in axis.findings]
    assert "1 run(s) used held-out color sets, out of the dataset on purpose: 0/1 succeeded" in found, found


def test_run_without_colors_is_rejected(tmp_path: Path) -> None:
    result = compare(tmp_path, [(None, "succeeded")])
    assert not result.passed
    assert any("has no color for 'bin_1'" in e for e in result.errors), format_comparison(result)
