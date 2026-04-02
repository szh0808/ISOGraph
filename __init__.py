"""
IsoGraph Role C — Environment, Verification & DGR.

Public API:
    IsoGraphEnvironment  — drop-in replacement for A's DummyEnvironment
    FGWVerifier          — Fused Gromov-Wasserstein graph verification
    DGRGenerator         — Diagnostic Graph Report generator
    ActionType / ActionResult — A-compatible action types
"""

from .isograph_env_c import IsoGraphEnvironment, ActionType, ActionResult
from .fgw_verification import FGWVerifier, FGWResult
from .dgr_generator import DGRGenerator, DGRConfig
from .graph_schema import (
    ImageDataSchema,
    OracleGraphSchema,
    NodeSchema,
    EdgeSchema,
    NodeType,
    EdgeType,
    load_oracle_graph,
    validate_graph_dict,
)
from .svm_wrapper import DummySVM, ONNXLayoutSVM, SVMBase, LocalGraph
from .image_utils import crop_and_resize, describe_patch, polygon_to_bbox
from .fgw_verification import TEMPORAL_EDGE_TYPES, SPATIAL_EDGE_TYPES
