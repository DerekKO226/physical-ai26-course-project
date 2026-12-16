"""Color Assignment axis: color sets (spec load), per-episode consistency and coverage (verify), run color sets (compare).

A recorded color is the palette color within COLOR_TOLERANCE in every channel
(the recorder stores float32), else unknown. An episode's color set is the
unordered set of its task objects' palette colors.

Per episode (Violation when broken): every object and container color is a
palette color, the objects' colors are distinct, the containers' colors are
exactly the objects' colors, and the task text says "<color> <phrase>" for
every object with a phrase.

Coverage (Violation when short): every object and every container has every
palette color in at least minEpisodesPerObjectColor episodes; every color set
that is not held out has at least minEpisodesPerColorSet episodes (seen); a
held-out color set has none.

A rollout run is covered on this axis when its colors form a color set that is
seen; runs in a held-out set are out of distribution on purpose (the held-out
evaluation), and are reported apart.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate
from ..object_property.coverage import COLOR_TOLERANCE, contains_phrase

RGB = tuple[float, float, float]
UNKNOWN = "(unknown color)"


@dataclass(frozen=True)
class PaletteColor:
    iri: URIRef
    name: str
    rgb: RGB


@dataclass(frozen=True)
class ColorSet:
    iri: URIRef
    colors: frozenset[str]
    held_out: bool

    @property
    def label(self) -> str:
        return " + ".join(sorted(self.colors))


@dataclass(frozen=True)
class Item:
    """A task object or container of a requirement."""

    iri: URIRef
    name: str
    phrase: str | None = None


@dataclass
class Requirement:
    iri: URIRef
    objects: list[Item]
    """The task objects, by name."""
    containers: list[Item]
    palette: list[PaletteColor]
    color_sets: list[ColorSet]
    """Every combination of palette colors, one per object, held-out ones marked (derived at spec load)."""
    min_object_color: int
    min_color_set: int
    min_assignment: int | None = None
    """Episodes each color-to-object assignment of every color set needs; None: not checked."""

    @property
    def items(self) -> list[Item]:
        return [*self.objects, *self.containers]

    def palette_name(self, rgb: RGB) -> str | None:
        for color in self.palette:
            if max(abs(a - b) for a, b in zip(rgb, color.rgb)) <= COLOR_TOLERANCE:
                return color.name
        return None

    def color_set(self, colors: frozenset[str]) -> ColorSet | None:
        return next((s for s in self.color_sets if s.colors == colors), None)


# ---- Spec load ----------------------------------------------------------------


def _rgb(graph: Graph, node) -> RGB | None:
    values = [graph.value(node, p) for p in (CP.colorR, CP.colorG, CP.colorB)]
    if any(v is None for v in values):
        return None
    try:
        return tuple(float(v.toPython()) for v in values)
    except (TypeError, ValueError):
        return None


def _palette(graph: Graph, owner) -> dict[URIRef, str]:
    return {c: str(graph.value(c, CP.colorName)) for c in graph.objects(owner, CP.hasPaletteColor) if graph.value(c, CP.colorName) is not None}


def expand_color_sets(graph: Graph) -> None:
    """Add a cp:ColorSet per combination of palette colors (one per task object) to each requirement, held-out ones marked.

    Requirements whose palette is smaller than the number of objects get none; the SHACL requirement shape reports them.
    """
    for req in set(graph.subjects(RDF.type, CP.ColorAssignmentRequirement)):
        n = len(set(graph.objects(req, CP.hasTaskObject)))
        palette = _palette(graph, req)
        held_out = [frozenset(_palette(graph, s)) for s in graph.objects(req, CP.excludesColorSet)]
        base = str(req) if isinstance(req, URIRef) else f"urn:cp:requirement:{req}"
        for combo in itertools.combinations(sorted(palette, key=lambda c: palette[c]), n) if n else ():
            node = URIRef(f"{base}/colorset/{'-'.join(palette[c] for c in combo)}")
            graph.add((req, CP.hasColorSet, node))
            graph.add((node, RDF.type, CP.ColorSet))
            for color in combo:
                graph.add((node, CP.hasPaletteColor, color))
            graph.add((node, CP.heldOut, Literal(frozenset(combo) in held_out)))
        for color in palette:  # stored as decimals, like the recorded colors
            for prop in (CP.colorR, CP.colorG, CP.colorB):
                value = graph.value(color, prop)
                python = value.toPython() if value is not None else None
                if isinstance(python, (int, float, Decimal)) and not isinstance(python, bool):
                    graph.set((color, prop, Literal(Decimal(str(python)), datatype=XSD.decimal)))


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    result = []
    for axis in graph.objects(dataset, CP.hasGeneralizationAxis):
        for req in graph.objects(axis, CP.hasRequirement):
            if (req, RDF.type, CP.ColorAssignmentRequirement) not in graph:
                continue
            objects = sorted(
                (Item(o, str(graph.value(o, CP.name)), None if graph.value(o, CP.phrase) is None else str(graph.value(o, CP.phrase)))
                 for o in graph.objects(req, CP.hasTaskObject)),
                key=lambda i: i.name,
            )
            containers = sorted((Item(c, str(graph.value(c, CP.name))) for c in graph.objects(req, CP.hasContainer)), key=lambda i: i.name)
            palette = []
            for color in graph.objects(req, CP.hasPaletteColor):
                rgb = _rgb(graph, color)
                if rgb is not None:
                    palette.append(PaletteColor(color, str(graph.value(color, CP.colorName)), rgb))
            names = {c.iri: c.name for c in palette}
            sets = [
                ColorSet(s, frozenset(names[c] for c in graph.objects(s, CP.hasPaletteColor) if c in names), graph.value(s, CP.heldOut) == Literal(True))
                for s in graph.objects(req, CP.hasColorSet)
            ]
            result.append(
                Requirement(
                    req, objects, containers, sorted(palette, key=lambda c: c.name), sorted(sets, key=lambda s: s.label),
                    int(graph.value(req, CP.minEpisodesPerObjectColor)), int(graph.value(req, CP.minEpisodesPerColorSet)),
                    None if graph.value(req, CP.minEpisodesPerAssignment) is None else int(graph.value(req, CP.minEpisodesPerAssignment)),
                )
            )
    return result


def required_objects(graph: Graph, dataset: URIRef) -> set[str]:
    return {i.name for r in requirements(graph, dataset) for i in r.items}


# ---- Recorded colors ------------------------------------------------------------


def owner_colors(graph: Graph, owner) -> dict[str, RGB]:
    """object name -> (r, g, b) of an episode or a run."""
    colors = {}
    for color in graph.objects(owner, CP.hasObjectColor):
        rgb = _rgb(graph, color)
        if rgb is not None:
            colors[str(graph.value(color, CP.name))] = rgb
    return colors


@dataclass
class Assignment:
    """The palette colors of one episode or run for one requirement."""

    colors: dict[str, str | None]
    """object or container name -> palette color name (None: not in the palette or not recorded)."""
    problems: list[str] = field(default_factory=list)

    def object_set(self, req: Requirement) -> frozenset[str] | None:
        """The objects' color set, or None when a color is unknown or two objects share one."""
        colors = [self.colors.get(o.name) for o in req.objects]
        if None in colors or len(set(colors)) != len(colors):
            return None
        return frozenset(colors)


def assignment(req: Requirement, rgb: dict[str, RGB], text: str | None, check_text: bool) -> Assignment:
    names = [i.name for i in req.items]
    result = Assignment({name: req.palette_name(rgb[name]) if name in rgb else None for name in names})
    unknown = [name for name in names if name in rgb and result.colors[name] is None]
    if unknown:
        shown = ", ".join(f"'{n}' {_fmt_rgb(rgb[n])}" for n in unknown)
        result.problems.append(f"color not in the palette: {shown}")
    object_colors = [result.colors.get(o.name) for o in req.objects]
    known = [c for c in object_colors if c is not None]
    if len(set(known)) != len(known):
        result.problems.append("two task objects have the same color")
    if req.containers and None not in object_colors:
        container_colors = sorted(c for c in (result.colors.get(i.name) for i in req.containers) if c is not None)
        if len(container_colors) == len(req.containers) and container_colors != sorted(object_colors):
            result.problems.append(
                f"the containers' colors ({', '.join(container_colors)}) are not the objects' colors ({', '.join(sorted(object_colors))})"
            )
    if check_text and text is not None:
        for o in req.objects:
            color = result.colors.get(o.name)
            if o.phrase and color and not contains_phrase(text, f"{color} {o.phrase}"):
                result.problems.append(f"the task text does not say \"{color} {o.phrase}\"")
    return result


def _fmt_rgb(rgb: RGB) -> str:
    return "(" + ", ".join(f"{v:g}" for v in rgb) + ")"


# ---- Dataset check -----------------------------------------------------------


@dataclass
class RequirementCoverage:
    req: Requirement
    object_counts: dict[str, Counter]
    """object or container name -> palette color name -> episodes."""
    set_counts: Counter
    """color set label -> episodes."""
    episodes: int
    assignment_counts: Counter = field(default_factory=Counter)
    """colors of the objects, in the order of ``req.objects`` -> episodes."""

    def short_assignments(self) -> dict[tuple[str, ...], int]:
        """The assignments (of color sets that are not held out) with too few episodes."""
        if self.req.min_assignment is None:
            return {}
        return {a: self.assignment_counts[a] for a in expected_assignments(self.req) if self.assignment_counts[a] < self.req.min_assignment}


def expected_assignments(req: Requirement) -> list[tuple[str, ...]]:
    """Every way to give a color set that is not held out to the objects."""
    return [p for s in req.color_sets if not s.held_out for p in itertools.permutations(sorted(s.colors))]


@dataclass
class ColorAssignmentCheck(AxisCheck):
    coverage: list[RequirementCoverage] = field(default_factory=list)

    def tables(self) -> list[ReportTable]:
        tables = []
        for cov in self.coverage:
            r = cov.req
            colors = [c.name for c in r.palette]
            rows = []
            for item in r.items:
                counts = cov.object_counts.get(item.name, Counter())
                met = all(counts[c] >= r.min_object_color for c in colors)
                rows.append([item.name, *(str(counts[c]) for c in colors), "met" if met else "NOT met"])
            tables.append(
                ReportTable(
                    "Color Assignment: episodes per object color", ["Object", *colors, "Status"], rows,
                    [f"each object and container needs every color in at least {r.min_object_color} episode(s)"],
                )
            )
            rows = []
            for s in r.color_sets:
                n = cov.set_counts[s.label]
                if s.held_out:
                    rows.append([s.label, str(n), "0 (held out)", "ok" if n == 0 else "NOT met"])
                else:
                    rows.append([s.label, str(n), str(r.min_color_set), "seen" if n >= r.min_color_set else "unseen"])
            seen = sum(1 for s in r.color_sets if not s.held_out and cov.set_counts[s.label] >= r.min_color_set)
            allowed = sum(1 for s in r.color_sets if not s.held_out)
            tables.append(
                ReportTable(
                    "Color Assignment: episodes per color set", ["Color set", "Episodes", "Needed", "Status"], rows,
                    [f"{seen}/{allowed} color sets seen; {len(r.color_sets) - allowed} held out; {cov.episodes} episodes"],
                )
            )
            if r.min_assignment is not None:
                expected = expected_assignments(r)
                counts = [cov.assignment_counts[a] for a in expected]
                met = len(expected) - len(cov.short_assignments())
                tables.append(
                    ReportTable(
                        "Color Assignment: episodes per color-to-object assignment",
                        ["Assignments", "Needed each", "Fewest", "Most", "Met"],
                        [[str(len(expected)), str(r.min_assignment), str(min(counts)), str(max(counts)), f"{met}/{len(expected)}"]],
                        [f"an assignment gives the colors of a set to {', '.join(o.name for o in r.objects)}"],
                    )
                )
        return tables

    def lines(self) -> list[str]:
        lines = []
        for table in self.tables():
            widths = [max(len(str(x)) for x in [c, *(row[i] for row in table.rows)]) for i, c in enumerate(table.columns)]
            lines.append(table.title)
            lines.append("  " + "  ".join(c.ljust(w) for c, w in zip(table.columns, widths)))
            lines.extend("  " + "  ".join(str(x).ljust(w) for x, w in zip(row, widths)) for row in table.rows)
            lines.extend(f"  {note}" for note in table.notes)
            lines.append("")
        return lines


def episode_texts(graph: Graph, dataset: URIRef) -> dict[int, str]:
    texts = {}
    for episode in graph.objects(dataset, CP.hasEpisode):
        text = graph.value(episode, CP.taskDescription)
        if text is not None:
            texts[int(graph.value(episode, CP["index"]))] = str(text)
    return texts


def check_color_assignment(graph: Graph, dataset: URIRef, axis: str) -> ColorAssignmentCheck:
    result = ColorAssignmentCheck(axis)
    episodes = {int(graph.value(e, CP["index"])): e for e in graph.objects(dataset, CP.hasEpisode)}
    texts = episode_texts(graph, dataset)
    for req in requirements(graph, dataset):
        names = [i.name for i in req.items]
        object_counts = {name: Counter() for name in names}
        set_counts: Counter = Counter()
        assignment_counts: Counter = Counter()
        problems: dict[str, list[int]] = {}
        for index in sorted(episodes):
            a = assignment(req, owner_colors(graph, episodes[index]), texts.get(index), check_text=True)
            for problem in a.problems:
                problems.setdefault(problem, []).append(index)
            for name in names:
                if a.colors.get(name):
                    object_counts[name][a.colors[name]] += 1
            colors = a.object_set(req)
            if colors is not None:
                set_counts[" + ".join(sorted(colors))] += 1
                assignment_counts[tuple(a.colors[o.name] for o in req.objects)] += 1
        coverage = RequirementCoverage(req, object_counts, set_counts, len(episodes), assignment_counts)
        result.coverage.append(coverage)
        for colors, n in sorted(coverage.short_assignments().items()):
            text = ", ".join(f"{color} {o.name}" for color, o in zip(colors, req.objects))
            result.findings.append(
                Finding("Violation", f"Assignment {text} has {n} episode(s); needs at least {req.min_assignment}", [str(req.iri)], axis)
            )

        for problem, indices in sorted(problems.items()):
            result.findings.append(
                Finding("Violation", f"Episode colors: {problem}", [f"{dataset}/episode/{i}" for i in indices], axis)
            )
        for item in req.items:
            name = item.name
            for color in req.palette:
                n = object_counts[name][color.name]
                node = URIRef(f"{req.iri}/objectcolor/{name}/{color.name}")
                for p, o in (
                    (RDF.type, CP.ObjectColorCoverage), (CP.hasTaskObject, item.iri), (CP.hasPaletteColor, color.iri),
                    (CP.episodeCount, index_literal(n)), (CP.covered, Literal(n >= req.min_object_color)),
                ):
                    result.derived.add((node, p, o))
            short = [f"{c.name} {object_counts[name][c.name]}" for c in req.palette if object_counts[name][c.name] < req.min_object_color]
            if short:
                result.findings.append(
                    Finding(
                        "Violation",
                        f"'{name}' has too few episodes with some colors (needs {req.min_object_color} each): {', '.join(short)}",
                        [str(req.iri)],
                        axis,
                    )
                )
        for s in req.color_sets:
            n = set_counts[s.label]
            result.derived.add((s.iri, CP.episodeCount, index_literal(n)))
            if s.held_out and n:
                result.findings.append(
                    Finding("Violation", f"Held-out color set {s.label} appears in {n} episode(s); it must appear in none", [str(s.iri)], axis)
                )
            elif not s.held_out and n < req.min_color_set:
                result.findings.append(
                    Finding("Violation", f"Color set {s.label} has {n} episode(s); needs at least {req.min_color_set}", [str(s.iri)], axis)
                )
    return result


# ---- Rollout comparison ------------------------------------------------------

RUNS_QUERY = """
SELECT ?run ?index ?status WHERE {
    ?rollout cp:hasRun ?run .
    ?run cp:index ?index ; cp:status ?status .
    FILTER (?status IN ("succeeded", "failed"))
}
"""


@dataclass
class ColorSetRunGroup:
    label: str
    episodes: int
    needed: int
    held_out: bool
    covered: bool
    runs: int = 0
    successes: int = 0

    @property
    def status(self) -> str:
        if self.label == UNKNOWN:
            return "-"
        if self.held_out:
            return "held out"
        return "seen" if self.covered else "unseen"


@dataclass
class ColorAssignmentComparison(AxisComparison):
    groups: list[dict[str, ColorSetRunGroup]] = field(default_factory=list)
    """One per requirement: color set label (or UNKNOWN) -> runs."""

    def _summary(self, groups: dict[str, ColorSetRunGroup]) -> str:
        parts = []
        for name, keep in (("seen", lambda g: g.covered), ("held out", lambda g: g.held_out),
                           ("unseen", lambda g: not g.covered and not g.held_out and g.label != UNKNOWN),
                           ("unknown colors", lambda g: g.label == UNKNOWN)):
            chosen = [g for g in groups.values() if keep(g)]
            runs = sum(g.runs for g in chosen)
            if runs or name == "seen":
                parts.append(f"{name} {rate(sum(g.successes for g in chosen), runs)}")
        total = sum(g.runs for g in groups.values())
        covered = sum(g.runs for g in groups.values() if g.covered)
        return f"covered: {covered}/{total} runs ({pct(covered, total)}); successes / runs: " + ", ".join(parts)

    def tables(self) -> list[ReportTable]:
        tables = []
        for groups in self.groups:
            rows = [
                [g.label, "" if g.label == UNKNOWN else str(g.episodes), "" if g.label == UNKNOWN else ("0 (held out)" if g.held_out else str(g.needed)),
                 g.status, f"{g.successes}/{g.runs}"]
                for g in groups.values() if g.runs
            ]
            tables.append(
                ReportTable("Color Assignment: rollout runs by color set", ["Color set", "Episodes", "Needed", "Status", "Successes / runs"], rows, [self._summary(groups)])
            )
        return tables

    def lines(self) -> list[str]:
        lines = []
        for groups in self.groups:
            lines.append("Color Assignment: rollout runs by color set (dataset episodes / needed, status, successes / runs)")
            for g in groups.values():
                if g.runs:
                    lines.append(f"  {g.label:<28} {g.episodes:>5} / {g.needed:<4} {g.status:<9} {g.successes}/{g.runs}")
            lines.append(f"  {self._summary(groups)}")
            lines.append("")
        return lines

    def hint_lines(self) -> list[str]:
        lines = [
            f"  record more episodes with the colors {g.label} (has {g.episodes}, needs {g.needed})"
            for groups in self.groups for g in groups.values()
            if g.runs and not g.covered and not g.held_out and g.label != UNKNOWN
        ]
        return (["Color Assignment: what to record next:", *lines, ""]) if lines else []


def compare_color_assignment(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> ColorAssignmentComparison:
    result = ColorAssignmentComparison(axis, {})
    reqs = requirements(graph, dataset)
    if not reqs:
        result.errors.append("The spec has no color assignment requirement; nothing to compare")
        return result
    episodes = {int(graph.value(e, CP["index"])): e for e in graph.objects(dataset, CP.hasEpisode)}
    runs = [
        (int(row["index"]), row.run, str(row.status) == "succeeded")
        for row in graph.query(RUNS_QUERY, initNs={"cp": CP}, initBindings={"rollout": rollout})
    ]
    result.run_covered = {index: True for index, _, _ in runs}
    for req in reqs:
        counts = Counter()
        for node in episodes.values():
            colors = assignment(req, owner_colors(graph, node), None, check_text=False).object_set(req)
            if colors is not None:
                counts[" + ".join(sorted(colors))] += 1
        groups = {
            s.label: ColorSetRunGroup(s.label, counts[s.label], req.min_color_set, s.held_out, not s.held_out and counts[s.label] >= req.min_color_set)
            for s in req.color_sets
        }
        groups[UNKNOWN] = ColorSetRunGroup(UNKNOWN, 0, 0, False, False)
        for index, node, succeeded in sorted(runs, key=lambda r: r[0]):
            colors = assignment(req, owner_colors(graph, node), None, check_text=False).object_set(req)
            color_set = req.color_set(colors) if colors is not None else None
            group = groups[color_set.label if color_set else UNKNOWN]
            group.runs += 1
            group.successes += succeeded
            if not group.covered:
                result.run_covered[index] = False
            placement = URIRef(f"{comparison}/colorset/{node.rsplit('/', 1)[-1]}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in (
                (RDF.type, CP.ColorSetPlacement), (CP.ofRun, node), (CP.ofRequirement, req.iri), (CP.covered, Literal(group.covered)),
            ):
                result.derived.add((placement, p, o))
            if color_set is not None:
                result.derived.add((placement, CP.inColorSet, color_set.iri))
        result.groups.append(groups)
        held = [g for g in groups.values() if g.held_out and g.runs]
        if held:
            n = sum(g.runs for g in held)
            result.findings.append(
                Finding(
                    "Info",
                    f"{n} run(s) used held-out color sets, out of the dataset on purpose: {sum(g.successes for g in held)}/{n} succeeded",
                    [str(req.iri)],
                    axis,
                )
            )
        unseen = [g for g in groups.values() if g.runs and not g.covered and not g.held_out and g.label != UNKNOWN]
        if unseen:
            result.findings.append(
                Finding(
                    "Warning",
                    f"{sum(g.runs for g in unseen)} run(s) used color sets with fewer dataset episodes than needed "
                    f"({', '.join(f'{g.label}: {g.episodes}/{g.needed}' for g in unseen)})",
                    [str(req.iri)],
                    axis,
                )
            )
        if groups[UNKNOWN].runs:
            g = groups[UNKNOWN]
            result.findings.append(
                Finding(
                    "Warning",
                    f"{g.runs} run(s) have a color outside the palette or two objects of one color ({g.runs - g.successes} failed)",
                    [str(req.iri)],
                    axis,
                )
            )
    return result
