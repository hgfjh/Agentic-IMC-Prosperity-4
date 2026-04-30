"""Local research-session scaffolding for Prosperity workflows."""

from .candidate_registry import list_candidate_specs, load_candidate_registry
from .contracts import PUBLIC_TOOL_SCHEMAS, list_public_tools
from .normalizers import (
    normalize_diversified_suite,
    normalize_idea_library_artifact,
    normalize_official_batch_artifact,
    normalize_offline_approval_bundle,
    normalize_round_aware_artifact,
)
from .promotion import summarize_promotion
from .service import ProsperityResearchService
from .session_store import ResearchSessionStore
from .synthesizer import (
    default_parent_labels,
    default_parent_labels_for_mode,
    default_round3_parent_labels,
    synthesize_round3_variants,
    synthesize_variants,
)

__all__ = [
    "PUBLIC_TOOL_SCHEMAS",
    "ProsperityResearchService",
    "ResearchSessionStore",
    "list_candidate_specs",
    "list_public_tools",
    "load_candidate_registry",
    "normalize_diversified_suite",
    "normalize_idea_library_artifact",
    "normalize_official_batch_artifact",
    "normalize_offline_approval_bundle",
    "normalize_round_aware_artifact",
    "summarize_promotion",
    "default_parent_labels",
    "default_parent_labels_for_mode",
    "default_round3_parent_labels",
    "synthesize_round3_variants",
    "synthesize_variants",
]
