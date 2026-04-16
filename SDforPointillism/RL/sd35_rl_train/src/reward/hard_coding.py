from __future__ import annotations

from typing import Any, Mapping, Optional

from .normalizer import clamp01


SLOT_MAP = {"present": 1.0, "weak": 0.5, "absent": 0.0}
STYLE_MAP = {"strong": 1.0, "moderate": 0.5, "none": 0.0}
ARTIFACT_MAP = {"none": 0.0, "minor": 0.4, "major": 1.0}


CATEGORY_WEIGHTS = {
    "objects": 0.30,
    "attributes": 0.20,
    "counts": 0.15,
    "relations": 0.20,
    "scene_background": 0.15,
}

STYLE_WEIGHTS = {
    "discrete_dot_marks": 0.22,
    "separated_color_touches": 0.18,
    "dot_based_form_building": 0.22,
    "style_coverage": 0.14,
    "style_consistency": 0.14,
    "non_pointillist_conflict": 0.10,
}

ARTIFACT_WEIGHTS = {
    "anatomy_breakage": 0.16,
    "object_geometry_error": 0.16,
    "part_duplication_or_loss": 0.16,
    "boundary_corruption": 0.10,
    "perspective_structure_error": 0.14,
    "local_texture_corruption": 0.10,
    "global_structure_failure": 0.18,
}


def _weighted_average(values: list[float], weights: list[float]) -> float:
    tw = float(sum(weights))
    if tw <= 0.0:
        return 0.0
    return float(sum(v * w for v, w in zip(values, weights))) / tw


def compute_slot_reward(slot_json: Mapping[str, Any]) -> float:
    """
    From Score_hard_coding.md:
    - map present/weak/absent -> 1/0.5/0
    - average within category
    - weighted average across categories, skipping empty categories and renormalizing weights
    """
    cat_scores: list[float] = []
    cat_weights: list[float] = []
    for cat, w in CATEGORY_WEIGHTS.items():
        items = slot_json.get(cat, [])
        if not isinstance(items, list) or not items:
            continue
        vals: list[float] = []
        for it in items:
            if not isinstance(it, Mapping):
                continue
            status = str(it.get("status") or "").strip().lower()
            # unknown -> conservative
            vals.append(float(SLOT_MAP.get(status, SLOT_MAP["absent"])))
        if not vals:
            continue
        cat_scores.append(float(sum(vals)) / float(len(vals)))
        cat_weights.append(float(w))
    return clamp01(_weighted_average(cat_scores, cat_weights))


def compute_style_reward(style_artifact_json: Mapping[str, Any]) -> float:
    """
    Uses the "style_check" field from Style_Artifact JSON.
    """
    style_check = style_artifact_json.get("style_check", {})
    if not isinstance(style_check, Mapping):
        return 0.0
    vals: list[float] = []
    ws: list[float] = []
    for k, w in STYLE_WEIGHTS.items():
        if k not in style_check:
            continue
        item = style_check.get(k)
        if not isinstance(item, Mapping):
            continue
        status = str(item.get("status") or "").strip().lower()
        vals.append(float(STYLE_MAP.get(status, STYLE_MAP["none"])))
        ws.append(float(w))
    return clamp01(_weighted_average(vals, ws))


def compute_artifact_penalty(style_artifact_json: Mapping[str, Any]) -> float:
    """
    Uses the "artifact_check" field from Style_Artifact JSON.
    """
    artifact_check = style_artifact_json.get("artifact_check", {})
    if not isinstance(artifact_check, Mapping):
        return 0.0
    vals: list[float] = []
    ws: list[float] = []
    for k, w in ARTIFACT_WEIGHTS.items():
        if k not in artifact_check:
            continue
        item = artifact_check.get(k)
        if not isinstance(item, Mapping):
            continue
        sev = str(item.get("severity") or "").strip().lower()
        # unknown -> conservative (major)
        vals.append(float(ARTIFACT_MAP.get(sev, ARTIFACT_MAP["major"])))
        ws.append(float(w))
    return clamp01(_weighted_average(vals, ws))

