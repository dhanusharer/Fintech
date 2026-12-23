"""
tests/test_verification_engine.py
Automated evaluation of Next Verification Engine rule triggering, precedence ordering,
deduplication, and external integration safeguard compliance.
"""
import pytest
from src.data.store import account_store
from src.services.verification import verification_service
from src.schemas.verification import VerificationPriority


@pytest.fixture(scope="module", autouse=True)
def setup_stores():
    if not account_store.is_loaded:
        account_store.load()


def test_verification_actions_for_acct_156301():
    """Verify that ACCT_156301 triggers appropriate deterministic verification recommendations."""
    resp = verification_service.get_verification_recommendations("ACCT_156301")

    assert resp.account_id == "ACCT_156301"
    assert resp.total_recommended_actions > 0
    assert len(resp.actions) == resp.total_recommended_actions

    # Check deduplication
    action_ids = [a.action_id for a in resp.actions]
    assert len(action_ids) == len(set(action_ids)), "Duplicate verification actions detected!"

    # Check precedence ordering: HIGH must precede MEDIUM, which must precede LOW
    priority_ranks = [
        0 if a.priority == VerificationPriority.HIGH else 1 if a.priority == VerificationPriority.MEDIUM else 2
        for a in resp.actions
    ]
    assert priority_ranks == sorted(priority_ranks), "Actions are not ordered by rule priority precedence!"

    # Check required fields and external integration safeguards
    for action in resp.actions:
        assert len(action.recommendation_title) > 0
        assert len(action.priority_rationale) > 0
        assert len(action.trigger_gap) > 0
        assert len(action.missing_information) > 0
        assert len(action.required_source) > 0
        assert len(action.owner_role) > 0
        assert len(action.required_permissions) > 0
        assert len(action.expected_verification_outcome) > 0
        assert len(action.limitations) > 0
        assert action.rule_version == "1.0.0"

        # External integration restriction check: must disclaim automatic action
        assert "not" in action.limitations.lower() or "requires" in action.limitations.lower() or "cannot" in action.limitations.lower()


def test_unsupported_recommendation_rate():
    """Verify across sample accounts that no action is generated without a valid trigger gap."""
    sample_ids = ["ACCT_156301", "ACCT_000000", "ACCT_000002", "ACCT_000003"]
    unsupported_count = 0
    total_actions_evaluated = 0

    for aid in sample_ids:
        resp = verification_service.get_verification_recommendations(aid)
        for act in resp.actions:
            total_actions_evaluated += 1
            if not act.trigger_gap or not act.triggering_evidence_ids:
                unsupported_count += 1

    unsupported_rate = unsupported_count / max(total_actions_evaluated, 1)
    assert unsupported_rate == 0.0, f"Unsupported recommendation rate is {unsupported_rate * 100:.2f}%, expected 0.0%!"
