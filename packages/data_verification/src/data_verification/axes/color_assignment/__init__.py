"""Color Assignment axis (STAR-Gen V-OBJ factors: manipulated object color, container color), for a task whose colors decide the behavior.

The objects and the containers they go into take colors from a palette that
change every episode (Toy Blocks Color Sorting): does the dataset give every
object and container every color, every color set that is not held out enough
episodes, and no episode to a held-out set? Is every episode consistent (palette
colors, distinct object colors, containers with the objects' colors, the task
text naming each object's color)?

Files:
  ontology.ttl        ColorAssignmentAxis, its requirement, palette colors, color sets, coverage and run placements
  shapes.ttl          SHACL rules on the dataset (every episode has the colors and a task text, spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has the colors)
  coverage.py         color sets (spec load), consistency and counts (verify), run color sets (compare)

The dataset's colors are ingested by the Object Properties axis (cp:ObjectColor,
from object_color.<name>); this axis adds the runs' colors from the rollout log.
"""

from __future__ import annotations

from rdflib import Graph, URIRef

from ...graph import CP, add_object_color
from ...rollout_log import RolloutLog
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import (
    check_color_assignment,
    compare_color_assignment,
    expand_color_sets,
    required_objects,
)

_NUMBER_FIELDS = [CP.colorR, CP.colorG, CP.colorB]
_WHOLE_FIELDS = [CP.minEpisodesPerObjectColor, CP.minEpisodesPerColorSet]


def _owner(spec: Graph, node) -> str | None:
    """A readable name for a requirement, palette color or color set of the spec."""
    if (node, None, CP.ColorAssignmentRequirement) in spec:
        return "color assignment requirement"
    name = spec.value(node, CP.colorName)
    if name is not None:
        return f"palette color {name}"
    name = spec.value(node, CP.name)
    return None if name is None else str(name)


class ColorAssignmentVerifier(Verifier):
    name = "color_assignment"
    axis_class = CP.ColorAssignmentAxis
    package = __name__

    def recorded_names(self, graph: Graph, dataset: URIRef) -> list[str]:
        return sorted(str(n) for n in graph.objects(dataset, CP.recordedColorObject))

    def ingest_rollout(self, log: RolloutLog, graph: Graph, rollout: URIRef) -> list[str]:
        for run in log.runs:
            for name, rgb in run.object_colors.items():
                add_object_color(graph, URIRef(f"{rollout}/run/{run.index}"), name, rgb)
        return []

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.ColorAssignmentAxis)):
            return []
        todo = todo_fields(spec, lambda n: _owner(spec, n))
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, _NUMBER_FIELDS, _WHOLE_FIELDS, lambda n: _owner(spec, n))
        if errors:
            return errors
        for req in spec.subjects(None, CP.ColorAssignmentRequirement):
            for field in _WHOLE_FIELDS:
                value = number(spec, req, field)
                if value is not None and value < 1:
                    errors.append(f"color assignment requirement: {field.split('#')[-1]} must be at least 1, got {value:g}")
        if not errors and not any(spec.subjects(None, CP.ColorAssignmentRequirement)):
            errors.append("Spec declares no cp:ColorAssignmentRequirement; nothing to check")
        return sorted(errors)

    def derive_spec(self, spec: Graph) -> None:
        expand_color_sets(spec)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        return [
            f"Dataset has no 'object_color.{name}' column, which the color assignment requirement names "
            "(record with the repository recorder and a task whose object_references lists it)"
            for name in sorted(required_objects(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_color_assignment(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_color_assignment(graph, rollout, dataset, comparison, self.name)
