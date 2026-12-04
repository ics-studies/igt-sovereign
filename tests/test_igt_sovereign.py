from __future__ import annotations

import json
from copy import deepcopy
from datetime import date

import pytest

from ics_igt_sovereign import __version__
from ics_igt_sovereign.cli import main
from ics_igt_sovereign.engine import review_igt_decision
from ics_igt_sovereign.models import IGTDecisionRecord, UnsafeIGTInput


def _evidence(evidence_id: str, grade: str = "E2") -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "source_title": f"Public governance file {evidence_id}",
        "source_uri": f"https://example.org/{evidence_id}",
        "published_on": "2026-01-15",
        "source_version": "1.0",
        "sha256": "a" * 64,
        "use_basis": "Public document for model adaptation",
        "applicable_standard": "ICS IGT governance record v1",
        "grade": grade,
        "human_confirmed": False,
    }


def _payload() -> dict[str, object]:
    return {
        "institution_id": "public-pension-1",
        "decision_id": "dec-2026-001",
        "title": "Long-horizon infrastructure allocation",
        "decision_date": "2026-11-30",
        "decision_summary": "Adopt a staged review before capital commitment.",
        "beneficiary_scope": ["future beneficiaries within a 100-year horizon"],
        "generational_horizon_years": 100,
        "evidence": [_evidence("igt-e1"), _evidence("igt-e2")],
        "assumptions": ["Inflation remains within the declared scenario range."],
        "uncertainties": ["Long-run technology substitution cannot be bounded."],
        "capital_effects": {
            "natural": "Measured exposure is uncertain.",
            "knowledge": "Institutional knowledge is retained.",
            "possibility": "A staged decision preserves exit options.",
            "negative_entropy": "Energy and information burden remain monitored.",
        },
        "reversibility": {
            "reversible": False,
            "rollback_plan": "Pause construction and restore the previous mandate.",
            "exit_plan": "Dispose through a pre-approved staged process.",
            "compensation_route": "Compensate affected beneficiaries through the reserve.",
        },
        "authority": {
            "decision_owner": "investment-committee",
            "revision_authority": "board",
            "reviewer": "chief-risk-officer",
            "next_review_date": "2027-06-30",
        },
        "disclosures": ["One scenario conflict remains unresolved."],
        "precedents": ["dec-2024-007"],
        "record_version": "0.1.0",
    }


def test_product_version_is_initial_semver() -> None:
    assert __version__ == "0.1.0"


def test_complete_record_is_ready_for_human_review() -> None:
    record = IGTDecisionRecord.from_dict(_payload())

    result = review_igt_decision(record, as_of=date(2026, 12, 4))

    assert result.status == "review_ready"
    assert result.gate_findings == ()
    assert result.truth_or_investment_finding is None
    assert result.claim_boundary.startswith("Decision support only")


def test_missing_future_beneficiaries_blocks_review() -> None:
    payload = _payload()
    payload["beneficiary_scope"] = []
    record = IGTDecisionRecord.from_dict(payload)

    result = review_igt_decision(record, as_of=date(2026, 12, 4))

    assert result.status == "blocked"
    assert "future_beneficiaries_missing" in {item.code for item in result.gate_findings}


def test_irreversible_decision_requires_exit_and_rollback() -> None:
    payload = deepcopy(_payload())
    payload["reversibility"]["rollback_plan"] = ""
    record = IGTDecisionRecord.from_dict(payload)

    result = review_igt_decision(record, as_of=date(2026, 12, 4))

    assert "irreversibility_controls_missing" in {
        item.code for item in result.gate_findings
    }


def test_stale_review_date_blocks_review() -> None:
    payload = deepcopy(_payload())
    payload["authority"]["next_review_date"] = "2026-11-01"
    record = IGTDecisionRecord.from_dict(payload)

    result = review_igt_decision(record, as_of=date(2026, 12, 4))

    assert "review_overdue" in {item.code for item in result.gate_findings}


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_human_confirmation_requires_json_boolean(value: object) -> None:
    evidence = _evidence("igt-e3", grade="E3")
    evidence["human_confirmed"] = value

    with pytest.raises(TypeError, match="JSON boolean"):
        IGTDecisionRecord.from_dict(
            {
                **_payload(),
                "evidence": [evidence],
            }
        )


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_reversibility_requires_json_boolean(value: object) -> None:
    payload = _payload()
    payload["reversibility"]["reversible"] = value

    with pytest.raises(TypeError, match="JSON boolean"):
        IGTDecisionRecord.from_dict(payload)


def test_e1_only_evidence_blocks_review() -> None:
    result = review_igt_decision(
        IGTDecisionRecord.from_dict(
            {
                **_payload(),
                "evidence": [_evidence("igt-e1", grade="E1")],
            }
        ),
        as_of=date(2026, 12, 4),
    )

    assert "documented_evidence_missing" in {
        item.code for item in result.gate_findings
    }


def test_malformed_evidence_sha_and_use_basis_are_rejected() -> None:
    invalid_sha = _evidence("igt-e1")
    invalid_sha["sha256"] = "not-a-sha"
    with pytest.raises(ValueError, match="sha256"):
        IGTDecisionRecord.from_dict({**_payload(), "evidence": [invalid_sha]})

    missing_basis = _evidence("igt-e1")
    missing_basis["use_basis"] = ""
    with pytest.raises(ValueError, match="use_basis"):
        IGTDecisionRecord.from_dict({**_payload(), "evidence": [missing_basis]})


def test_missing_capital_class_blocks_review() -> None:
    payload = _payload()
    del payload["capital_effects"]["natural"]

    result = review_igt_decision(
        IGTDecisionRecord.from_dict(payload),
        as_of=date(2026, 12, 4),
    )

    assert "capital_effects_incomplete" in {
        item.code for item in result.gate_findings
    }


def test_contradicted_evidence_requires_disclosure() -> None:
    result = review_igt_decision(
        IGTDecisionRecord.from_dict(
            {
                **_payload(),
                "evidence": [_evidence("igt-contradicted", "CONTRADICTED")],
                "disclosures": [],
            }
        ),
        as_of=date(2026, 12, 4),
    )

    assert "evidence_contradiction_unresolved" in {
        item.code for item in result.gate_findings
    }


def test_e3_e4_without_human_confirmation_is_rejected() -> None:
    for grade in ("E3", "E4"):
        with pytest.raises(ValueError, match="human confirmation"):
            IGTDecisionRecord.from_dict(
                {
                    **_payload(),
                    "evidence": [_evidence(f"igt-{grade}", grade=grade)],
                }
            )


def test_gate_findings_are_sorted_by_stable_code() -> None:
    payload = _payload()
    payload["beneficiary_scope"] = []
    payload["capital_effects"] = {}
    payload["authority"]["next_review_date"] = "2026-11-01"

    result = review_igt_decision(
        IGTDecisionRecord.from_dict(payload),
        as_of=date(2026, 12, 4),
    )

    codes = [item.code for item in result.gate_findings]
    assert codes == sorted(codes)


def test_record_digest_is_stable_across_evidence_order() -> None:
    payload = _payload()
    reversed_payload = deepcopy(payload)
    reversed_payload["evidence"] = list(reversed(reversed_payload["evidence"]))

    first = review_igt_decision(
        IGTDecisionRecord.from_dict(payload), as_of=date(2026, 12, 4)
    )
    second = review_igt_decision(
        IGTDecisionRecord.from_dict(reversed_payload), as_of=date(2026, 12, 4)
    )

    assert first.record_digest == second.record_digest
    assert len(first.record_digest) == 64


def test_prohibited_decision_outputs_are_rejected() -> None:
    payload = _payload()
    payload["investment_recommendation"] = "Buy"

    with pytest.raises(UnsafeIGTInput, match="prohibited"):
        IGTDecisionRecord.from_dict(payload)


def test_cli_reviews_local_json(tmp_path, capsys) -> None:
    source = tmp_path / "igt.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")

    assert main(["review", "--input", str(source)]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["product_id"] == "igt-sovereign"
    assert output["product_version"] == "0.1.0"
    assert output["status"] == "review_ready"


def test_cli_status_uses_exact_product_context(capsys) -> None:
    assert main(["status"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["product_id"] == "igt-sovereign"
    assert output["product_version"] == "0.1.0"
    assert output["mit_arbiter_included"] is True
