# Color Assignment: Object and Container Colors

This guide describes the color-assignment check, the generalization axis added
for the advanced-level task Toy Blocks Color Sorting
(`HCIS-ToyBlocksColorSorting-SingleArm-v0`). The workflow, the store, the
`verify` and `compare` commands and the queries are common to every axis and
are described in [Data Verification](data_verification.md).

## 1. What the check does and why

**Background**

In Toy Blocks Color Sorting the three blocks (bridge, cylinder, triangle) take
three distinct colors of a six-color palette at every reset, and the three
bins, which stay at fixed positions, take the same three colors in another
random order. A block belongs in the bin of its own color, so the colors
decide where the arm goes. Four of the twenty three-color sets are held out of
the demonstrations and kept for the held-out evaluation
(`eval/toy_blocks_color_sorting_heldout_eval.py`).

STAR-Gen (Gao et al., arXiv:2503.01238) lists the two factors involved under
**V-OBJ, Visual Task Object**: "manipulated object color" and "other
task-relevant object color (e.g., container an object is placed in)". V-OBJ is
defined as changes "that do not affect behavior"; here they do, and STAR-Gen
has no axis for that combination. The axis is therefore annotated
`cp:starGenAxis "V-OBJ"` for its factors, and its class comment states the
difference.

| Axis | Factors | Axis class / verifier / spec file | Requirement class | Data |
|---|---|---|---|---|
| Color Assignment (V-OBJ factors, behavior-relevant) | manipulated object color, container color | `cp:ColorAssignmentAxis` / `color_assignment` / `color_assignment.ttl` | `cp:ColorAssignmentRequirement` | `object_color.<obj>` per block and bin; each episode's task text |

Why it matters: the policy has to tie a block's color to the bin of the same
color. A dataset in which a block never takes some color, a bin never shows
some color, or some color set never appears, leaves that pairing unseen; a
held-out set that leaks into the dataset would make the held-out evaluation
meaningless. A recording bug (a color outside the palette, two blocks of one
color, bins that do not carry the blocks' colors, a task text that names the
wrong color) would teach the wrong pairing.

## 2. The checks

**Background**

A recorded color is a palette color when every channel is within 0.001 of it
(the recorder stores float32). An episode's **color set** is the unordered set
of the blocks' colors.

Per episode (Violation, listing the episodes):

- every block and bin color is a palette color;
- the blocks have distinct colors;
- the bins have exactly the blocks' colors (each block has one bin of its color);
- for each block with a `cp:phrase`, the task text says "`<color> <phrase>`"
  (whole words, case-insensitive), e.g. "red bridge".

Over the dataset (Violation):

- each block and each bin has each palette color in at least
  `minEpisodesPerObjectColor` episodes;
- each color set that is not held out has at least `minEpisodesPerColorSet`
  episodes (it is *seen*);
- optionally (`minEpisodesPerAssignment`), every way to give the colors of such a set to the
  objects has that many episodes (5 colors and 3 objects: 10 sets x 6 = 60 assignments)
- a held-out color set has no episode.

When the spec is loaded, every combination of palette colors with one color
per block is added to the requirement as a `cp:ColorSet` (`cp:hasColorSet`),
the held-out ones marked `cp:heldOut true`; `verify` stores each set's
`cp:episodeCount`, and one `cp:ObjectColorCoverage` per object and color.

## 3. The spec

**Required**

Copy `specs/toy_blocks_color_sorting/color_assignment.ttl` and fill in the two
minimums. The objects, the palette (color words and RGB from
`sorting.PALETTE`), the held-out sets (`sorting.HELDOUT_COLOR_SETS`) and the
task-text phrases are already filled in from the task; change them only when
the task changes.

```turtle
spec:sorting_colors a cp:ColorAssignmentRequirement ;
    cp:hasTaskObject spec:bridge , spec:cylinder , spec:triangle ;
    cp:hasContainer spec:bin_1 , spec:bin_2 , spec:bin_3 ;
    cp:hasPaletteColor spec:red , spec:yellow , spec:green , spec:cyan , spec:blue , spec:purple ;
    cp:excludesColorSet spec:heldout_red_yellow_cyan , ... ;
    cp:minEpisodesPerObjectColor 30 ;
    cp:minEpisodesPerColorSet 10 .
```

Containers are optional (a task without them checks only the objects); with
containers, there must be one per object. A held-out set needs one palette
color per object.

```bash
uv run python scripts/store.py ingest --dataset datasets/local/<ds>
uv run python scripts/store.py verify --store stores/<ds> \
    --spec my_specs/color_sorting/object_pose.ttl my_specs/color_sorting/image_augmentation.ttl \
           my_specs/color_sorting/color_assignment.ttl
```

## 4. Reading the reports

**Background**

`verify` prints two tables: episodes per object color (one row per block and
bin, one column per palette color, `met` / `NOT met`) and episodes per color
set (`seen` / `unseen`; held-out sets show `0 (held out)` and `ok` when
absent).

`compare` reads the colors each rollout run started with (the rollout log's
`object_color` factor, written by `scripts/rollout.py`) and groups the runs by
color set: `seen`, `unseen`, `held out` or `(unknown color)`. A run is covered
on this axis only in a seen set. Runs in held-out sets are reported apart, as
an Info finding with their success rate: they are out of distribution on
purpose, which is what the held-out evaluation measures. Hints suggest
recording more episodes of unseen sets that rollouts used.

Rollout logs written before the `object_color` factor existed cannot be
compared on this axis (the rollout shape reports the missing colors).
