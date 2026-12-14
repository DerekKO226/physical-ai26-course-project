"""Build a local two-instruction variant of Eric-Hong/toyblocks-collection-act-v6."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def replace(table, key, values):
    field = table.schema.field(key)
    return table.set_column(table.schema.get_field_index(key), field, pa.array(values, type=field.type))


def build(src, dst):
    info = json.loads((src / "meta/info.json").read_text())
    stats = json.loads((src / "meta/stats.json").read_text())
    assert (info["total_tasks"], info["total_frames"], info["total_episodes"]) == (1, 450450, 198)
    name, = pd.read_parquet(src / "meta/tasks.parquet").index
    texts = [name, "pick up the green object, the blue object and the red object and place them into the storage box."]
    dst.mkdir()
    (dst / "videos").symlink_to((src / "videos").resolve(), target_is_directory=True)
    ep_path = Path("meta/episodes/chunk-000/file-000.parquet")
    data_path = Path("data/chunk-000/file-000.parquet")
    for path in (ep_path, data_path):
        (dst / path).parent.mkdir(parents=True)
    ep = pq.read_table(src / ep_path)
    data = pq.read_table(src / data_path)
    assert ep["episode_index"].to_pylist() == list(range(198))
    assert ep["length"].to_pylist() == [2275] * 198
    # Alternate within the 150 and 48 episode recording batches.
    ids = np.arange(198) % 2
    labels = ids[data["episode_index"].to_numpy()]
    assert np.bincount(labels).tolist() == [225225, 225225]
    ep = replace(ep, "tasks", [[texts[i]] for i in ids])
    for key in stats["task_index"]:
        if key == "count":
            continue
        value = np.quantile(labels, int(key[1:]) / 100) if key.startswith("q") else getattr(labels, key)()
        stats["task_index"][key] = [value.item()]
        ep = replace(ep, "stats/task_index/" + key, [[0 if key == "std" else int(i)] for i in ids])
    info["total_tasks"] = 2
    for key, obj in (("info", info), ("stats", stats)):
        (dst / f"meta/{key}.json").write_text(json.dumps(obj, indent=2))
    pd.DataFrame({"task_index": [0, 1]}, index=texts).to_parquet(dst / "meta/tasks.parquet")
    pq.write_table(ep, dst / ep_path)
    pq.write_table(replace(data, "task_index", labels), dst / data_path)
    check = pq.read_table(dst / data_path)
    assert data.drop(["task_index"]).equals(check.drop(["task_index"]))
    assert (dst / "videos").samefile(src / "videos")
    assert np.array_equal(check["task_index"].to_numpy(), labels)
    print("Validated 99 episodes per instruction, all other frame columns unchanged.")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
