"""
Pydantic JSON Schema for IsoGraph Oracle Graph Data.

Provides strict validation for the oracle graph format shared between:
- Role B (data rendering engine): produces oracle graphs
- Role C (environment / verification): consumes oracle graphs

Validates the 11 hallucination-type node taxonomy, edge ontology,
and structural constraints (z-index ordering, coordinate ranges, etc.).
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ============================================================================
# Enumerations
# ============================================================================

class NodeType(str, Enum):
    """All recognized visual-entity node types in the oracle graph."""
    MAIN_TEXT = "MAIN_TEXT"
    ANNOTATION = "ANNOTATION"
    SIDE_MARGINALIA = "SIDE_MARGINALIA"
    ADDED_TEXT = "ADDED_TEXT"
    EDIT_MARK = "EDIT_MARK"
    PUNCTUATION = "PUNCTUATION"
    IMAGE_REGION = "IMAGE_REGION"
    SEAL = "SEAL"
    HEADER = "HEADER"
    INTERLINEAR = "INTERLINEAR"
    UNKNOWN = "UNKNOWN"


class EdgeType(str, Enum):
    """Directed edge types in the oracle graph ontology."""
    READS_AFTER = "READS_AFTER"
    ANNOTATES = "ANNOTATES"
    OVERLAPS = "OVERLAPS"
    INVERTS = "INVERTS"
    REPLACES = "REPLACES"
    DESCRIBES = "DESCRIBES"


# z-index tiers: higher z-index means visually on top
_Z_INDEX_MINIMUM: Dict[NodeType, int] = {
    NodeType.SEAL: 3,
    NodeType.EDIT_MARK: 2,
    NodeType.PUNCTUATION: 2,
    NodeType.SIDE_MARGINALIA: 2,
    NodeType.ANNOTATION: 2,
    NodeType.INTERLINEAR: 2,
}

COORD_MIN = 0
COORD_MAX = 1000


# ============================================================================
# Schema models
# ============================================================================

class NodeAttributes(BaseModel):
    """Optional visual attributes attached to a node."""
    group_id: Optional[str] = None
    z_index: int = Field(default=1, ge=0)
    color: str = Field(default="black")


class NodeSchema(BaseModel):
    """A single visual-entity node in the oracle graph.

    Accepts *either* an 8-point ``polygon`` or a 4-value ``bbox``.
    If only ``bbox`` is provided it is automatically expanded into a
    polygon.  This ensures compatibility with both PPT Slide 33
    (``bbox``) and A's demo JSON (``polygon``).
    """
    node_id: str
    polygon: Optional[List[float]] = Field(
        default=None,
        description="8-point polygon [x1,y1,x2,y2,x3,y3,x4,y4] in [0,1000]",
    )
    bbox: Optional[List[float]] = Field(
        default=None,
        description="4-value bbox [x_min,y_min,x_max,y_max] in [0,1000]",
    )
    text: str = ""
    type: NodeType = NodeType.UNKNOWN
    attributes: NodeAttributes = Field(default_factory=NodeAttributes)

    @model_validator(mode="after")
    def normalise_geometry(self) -> "NodeSchema":
        """Ensure ``polygon`` is always populated (8 values)."""
        if self.polygon is not None and len(self.polygon) == 8:
            pass  # already good
        elif self.bbox is not None and len(self.bbox) == 4:
            x1, y1, x2, y2 = self.bbox
            self.polygon = [x1, y1, x2, y1, x2, y2, x1, y2]
        elif self.polygon is not None and len(self.polygon) == 4:
            x1, y1, x2, y2 = self.polygon
            self.polygon = [x1, y1, x2, y1, x2, y2, x1, y2]
        else:
            raise ValueError(
                f"Node '{self.node_id}': supply either polygon (8 values) "
                f"or bbox (4 values)"
            )
        return self

    @field_validator("polygon", mode="before")
    @classmethod
    def validate_polygon_range(cls, v):
        if v is None:
            return v
        for i, coord in enumerate(v):
            if not (COORD_MIN <= coord <= COORD_MAX):
                raise ValueError(
                    f"polygon[{i}]={coord} out of [{COORD_MIN}, {COORD_MAX}]"
                )
        return v

    @field_validator("bbox", mode="before")
    @classmethod
    def validate_bbox_range(cls, v):
        if v is None:
            return v
        for i, coord in enumerate(v):
            if not (COORD_MIN <= coord <= COORD_MAX):
                raise ValueError(
                    f"bbox[{i}]={coord} out of [{COORD_MIN}, {COORD_MAX}]"
                )
        return v

    @model_validator(mode="after")
    def validate_z_index_for_type(self) -> "NodeSchema":
        min_z = _Z_INDEX_MINIMUM.get(self.type)
        if min_z is not None and self.attributes.z_index < min_z:
            raise ValueError(
                f"Node '{self.node_id}' of type {self.type.value} requires "
                f"z_index >= {min_z}, got {self.attributes.z_index}"
            )
        return self

    def get_bbox(self) -> List[float]:
        """Axis-aligned bounding box [x_min, y_min, x_max, y_max]."""
        if self.polygon:
            xs = self.polygon[0::2]
            ys = self.polygon[1::2]
            return [min(xs), min(ys), max(xs), max(ys)]
        if self.bbox:
            return list(self.bbox)
        return [0, 0, 0, 0]


class EdgeSchema(BaseModel):
    """A directed edge in the oracle graph."""
    source: str
    target: str
    type: EdgeType


class OracleGraphSchema(BaseModel):
    """The full oracle graph Gg = (V, E)."""
    nodes: List[NodeSchema]
    edges: List[EdgeSchema]

    @model_validator(mode="after")
    def validate_edge_references(self) -> "OracleGraphSchema":
        node_ids = {n.node_id for n in self.nodes}
        for e in self.edges:
            if e.source not in node_ids:
                raise ValueError(f"Edge source '{e.source}' not in node set")
            if e.target not in node_ids:
                raise ValueError(f"Edge target '{e.target}' not in node set")
        return self

    @model_validator(mode="after")
    def validate_inversion_edges(self) -> "OracleGraphSchema":
        """INVERTS edges must originate from EDIT_MARK nodes."""
        type_map = {n.node_id: n.type for n in self.nodes}
        for e in self.edges:
            if e.type == EdgeType.INVERTS:
                src_type = type_map.get(e.source)
                if src_type not in (NodeType.EDIT_MARK, None):
                    raise ValueError(
                        f"INVERTS edge from '{e.source}' (type={src_type}) "
                        f"should originate from an EDIT_MARK node"
                    )
        return self

    @model_validator(mode="after")
    def validate_seal_no_reads_after(self) -> "OracleGraphSchema":
        """SEAL nodes must never participate in READS_AFTER edges.

        Seals are visual overlays, not part of the logical reading
        sequence.  A model that inserts a seal into the reading chain
        commits a structural hallucination.
        """
        seal_ids = {n.node_id for n in self.nodes if n.type == NodeType.SEAL}
        if not seal_ids:
            return self
        for e in self.edges:
            if e.type == EdgeType.READS_AFTER:
                if e.source in seal_ids:
                    raise ValueError(
                        f"SEAL node '{e.source}' must not be the source "
                        f"of a READS_AFTER edge (seals are not in the "
                        f"logical reading chain)"
                    )
                if e.target in seal_ids:
                    raise ValueError(
                        f"SEAL node '{e.target}' must not be the target "
                        f"of a READS_AFTER edge (seals are not in the "
                        f"logical reading chain)"
                    )
        return self


class ImageMetadata(BaseModel):
    """Pixel dimensions of the source image."""
    width: int = Field(default=1000, gt=0)
    height: int = Field(default=1000, gt=0)


class ImageDataSchema(BaseModel):
    """Top-level schema for a single annotated image sample.

    Accepts both ``adversarial_scenario`` (A's convention) and
    ``hallucination_type`` (PPT Slide 33 convention) — the values
    are merged into ``adversarial_scenario``.
    """
    image_id: str
    adversarial_scenario: str = "UNKNOWN"
    hallucination_type: Optional[str] = None
    metadata: ImageMetadata = Field(default_factory=ImageMetadata)
    oracle_graph: OracleGraphSchema

    @model_validator(mode="after")
    def merge_scenario_field(self) -> "ImageDataSchema":
        if self.hallucination_type and self.adversarial_scenario == "UNKNOWN":
            self.adversarial_scenario = self.hallucination_type
        return self


# ============================================================================
# Convenience helpers
# ============================================================================

def load_oracle_graph(path: str) -> ImageDataSchema:
    """Load and validate an oracle graph JSON file."""
    import json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ImageDataSchema.model_validate(data)


def validate_graph_dict(data: dict) -> OracleGraphSchema:
    """Validate a raw graph dict (nodes + edges only)."""
    return OracleGraphSchema.model_validate(data)
