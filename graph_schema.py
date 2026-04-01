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
from typing import Dict, List, Optional, Any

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
    """A single visual-entity node in the oracle graph."""
    node_id: str
    polygon: List[float] = Field(
        ...,
        min_length=8,
        max_length=8,
        description="8-point polygon [x1,y1,x2,y2,x3,y3,x4,y4] in [0,1000]",
    )
    text: str = ""
    type: NodeType = NodeType.UNKNOWN
    attributes: NodeAttributes = Field(default_factory=NodeAttributes)

    @field_validator("polygon")
    @classmethod
    def validate_polygon_range(cls, v: List[float]) -> List[float]:
        for i, coord in enumerate(v):
            if not (COORD_MIN <= coord <= COORD_MAX):
                raise ValueError(
                    f"polygon[{i}]={coord} out of [{COORD_MIN}, {COORD_MAX}]"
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

    @property
    def bbox(self) -> List[float]:
        """Axis-aligned bounding box [x_min, y_min, x_max, y_max]."""
        xs = self.polygon[0::2]
        ys = self.polygon[1::2]
        return [min(xs), min(ys), max(xs), max(ys)]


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


class ImageMetadata(BaseModel):
    """Pixel dimensions of the source image."""
    width: int = Field(default=1000, gt=0)
    height: int = Field(default=1000, gt=0)


class ImageDataSchema(BaseModel):
    """Top-level schema for a single annotated image sample."""
    image_id: str
    adversarial_scenario: str = "UNKNOWN"
    metadata: ImageMetadata = Field(default_factory=ImageMetadata)
    oracle_graph: OracleGraphSchema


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
