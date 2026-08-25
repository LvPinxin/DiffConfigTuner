from pathlib import Path

import pytest

from diffconfig.observation_cost_ledger import ObservationCostLedger, load_jsonl


SCHEMA = Path(__file__).resolve().parents[1] / "schemas/observation_cost_ledger.schema.json"


def make_ledger() -> ObservationCostLedger:
    return ObservationCostLedger("run", "protocol", "context", "qehvi", 42)


def test_ledger_counts_unique_target_feedback_and_round_trips(tmp_path):
    ledger = make_ledger()
    ledger.append(
        event_type="proposal",
        phase="initialization",
        configuration_key="a",
        proposal_source="mixed_space_maximin",
        selection_visible=True,
        target_feedback_counted=False,
        post_hoc_access=False,
        source_history_access=False,
        recovery_event=False,
        duplicate=False,
    )
    ledger.append(
        event_type="target_observation",
        phase="initialization",
        configuration_key="a",
        proposal_source="mixed_space_maximin",
        selection_visible=True,
        target_feedback_counted=True,
        post_hoc_access=False,
        source_history_access=False,
        recovery_event=False,
        duplicate=False,
        visible_observation_count_before=0,
        visible_observation_count_after=1,
        objective_values={"latency_ms": 1.0, "peak_vram_gb": 2.0, "lpips_score": 0.1},
    )
    ledger.validate(SCHEMA, expected_target_budget=1)
    output = tmp_path / "ledger.jsonl"
    ledger.write_jsonl(output)
    assert len(load_jsonl(output)) == 2
    assert ledger.cost_summary()["selection_time_target_observations"] == 1


def test_ledger_rejects_duplicate_target_feedback():
    ledger = make_ledger()
    for _ in range(2):
        ledger.append(
            event_type="target_observation",
            phase="continuation",
            configuration_key="same",
            proposal_source="random",
            selection_visible=True,
            target_feedback_counted=True,
            post_hoc_access=False,
            source_history_access=False,
            recovery_event=False,
            duplicate=False,
        )
    with pytest.raises(ValueError, match="duplicate"):
        ledger.validate(SCHEMA)


def test_ledger_rejects_visible_count_jump_and_early_posthoc():
    jumped = make_ledger()
    jumped.append(
        event_type="proposal",
        phase="continuation",
        configuration_key="a",
        proposal_source="qehvi",
        selection_visible=True,
        target_feedback_counted=False,
        post_hoc_access=False,
        source_history_access=False,
        recovery_event=False,
        duplicate=False,
        visible_observation_count_before=0,
        visible_observation_count_after=1,
    )
    with pytest.raises(ValueError, match="transition"):
        jumped.validate(SCHEMA)

    early = make_ledger()
    early.append(
        event_type="post_hoc_scoring",
        phase="scoring",
        configuration_key="a",
        proposal_source="complete_grid",
        selection_visible=False,
        target_feedback_counted=False,
        post_hoc_access=True,
        source_history_access=False,
        recovery_event=False,
        duplicate=False,
        visible_observation_count_before=0,
        visible_observation_count_after=0,
        objective_values={"latency_ms": 1.0, "peak_vram_gb": 2.0, "lpips_score": 0.1},
    )
    with pytest.raises(ValueError, match="before the target budget completed"):
        early.validate(SCHEMA, expected_target_budget=1)


def test_duplicate_proposal_is_logged_without_target_charge():
    ledger = make_ledger()
    ledger.append(
        event_type="duplicate_proposal",
        phase="continuation",
        configuration_key="a",
        proposal_source="structured_tpe",
        selection_visible=True,
        target_feedback_counted=False,
        post_hoc_access=False,
        source_history_access=False,
        recovery_event=False,
        duplicate=True,
        visible_observation_count_before=0,
        visible_observation_count_after=0,
    )
    ledger.validate(SCHEMA, expected_target_budget=0)
    assert ledger.cost_summary()["duplicate_proposals"] == 1
    assert ledger.cost_summary()["selection_time_target_observations"] == 0
