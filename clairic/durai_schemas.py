"""Sample: Define the 6 Durai S2 domains, envelope schemas, Laya 3-candidate check, and RL hillclimb schemas."""
from clairic.teacher_batch import envelope_schema

DURAI_DOMAINS = (
    "durai_app_spec",
    "durai_laya_three_candidates",
    "durai_sdk_bug_ticket",
    "durai_failure_triage",
    "durai_rl_hillclimb_proposal",
    "general_unseen_schema",
)

TRIAGE_ORIGINS = ("candidate", "fixture", "evaluator", "provider", "guard", "budget", "stale", "unknown")
TRIAGE_CHOICES = (
    "SUBMIT_FOR_REVIEW",
    "RETRY_CANDIDATE",
    "REPEAT_EVALUATION",
    "STOP_STALE",
    "STOP_FIXTURE",
    "STOP_PROVIDER",
    "STOP_STALLED",
    "STOP_BUDGET",
    "STOP_INFRASTRUCTURE",
    "STOP_NEEDS_REVIEW",
)
STRATEGIES = ("SINGLE", "SUBAGENTS", "TEAM")


def envelope_schema_for(field_properties, required=None):
    # Sample: Wrap vendor schema into Clairic label envelope schema.
    raw = {
        "type": "object",
        "properties": field_properties,
        "required": list(required if required is not None else field_properties.keys()),
        "additionalProperties": False,
    }
    return envelope_schema(raw)


def app_spec_schema():
    # Sample: Build Durai app creation extraction schema from chat prompt plus ontology, context, and RL stores.
    return {
        "type": "object",
        "properties": {
            "app_name": {"type": ["string", "null"]},
            "domain_profile": {"type": ["string", "null"]},
            "strategy": {"type": ["string", "null"], "enum": [*STRATEGIES, None]},
            "ontology_pack_id": {"type": ["string", "null"]},
            "requires_postgresql": {"type": ["boolean", "null"]},
            "primary_risk": {"type": ["string", "null"]},
        },
        "required": ["app_name", "domain_profile", "strategy", "ontology_pack_id", "requires_postgresql", "primary_risk"],
        "additionalProperties": False,
    }


def failure_triage_schema():
    # Sample: Build Durai SDK and build failure_triage schema matching phase, origin, reasonCode, and choice.
    return {
        "type": "object",
        "properties": {
            "phase": {"type": ["string", "null"]},
            "origin": {"type": ["string", "null"], "enum": [*TRIAGE_ORIGINS, None]},
            "reasonCode": {"type": ["string", "null"]},
            "choice": {"type": ["string", "null"], "enum": [*TRIAGE_CHOICES, None]},
            "severity": {"type": ["string", "null"], "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", None]},
        },
        "required": ["phase", "origin", "reasonCode", "choice", "severity"],
        "additionalProperties": False,
    }


def hillclimb_policy_candidate_schema():
    # Sample: Build Durai self-improvement hillclimb policy_candidate schema restricted to PROPOSED status.
    return {
        "type": "object",
        "properties": {
            "target_rule": {"type": ["string", "null"]},
            "proposed_change": {"type": ["string", "null"]},
            "status": {"type": "string", "enum": ["PROPOSED"]},
            "expected_metric": {"type": ["string", "null"]},
            "requires_human_approval": {"type": "boolean"},
        },
        "required": ["target_rule", "proposed_change", "status", "expected_metric", "requires_human_approval"],
        "additionalProperties": False,
    }


def validate_three_candidates(candidates):
    # Sample: Accept 3 candidate dicts with fields key and raise on fewer or more candidates.
    if not isinstance(candidates, list) or len(candidates) != 3:
        raise ValueError("EXPECTED_THREE_CANDIDATES")
    return all(isinstance(item, dict) and isinstance(item.get("fields"), dict) for item in candidates)
