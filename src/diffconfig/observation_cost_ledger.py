from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator


@dataclass(frozen=True)
class LedgerEvent:
    schema_version: int
    run_id: str
    protocol_id: str
    context_id: str
    method_id: str
    seed: int
    event_index: int
    event_type: str
    phase: str
    selection_visible: bool
    target_feedback_counted: bool
    post_hoc_access: bool
    source_history_access: bool
    recovery_event: bool
    duplicate: bool
    timestamp_utc: str | None = None
    configuration_key: str | None = None
    proposal_source: str | None = None
    visible_observation_count_before: int = 0
    visible_observation_count_after: int = 0
    objective_values: dict[str, float] | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ObservationCostLedger:
    def __init__(
        self,
        run_id: str,
        protocol_id: str,
        context_id: str,
        method_id: str,
        seed: int,
    ) -> None:
        self.run_id = run_id
        self.protocol_id = protocol_id
        self.context_id = context_id
        self.method_id = method_id
        self.seed = seed
        self._events: list[LedgerEvent] = []

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        return tuple(self._events)

    def append(self, **values: Any) -> LedgerEvent:
        event = LedgerEvent(
            schema_version=1,
            run_id=self.run_id,
            protocol_id=self.protocol_id,
            context_id=self.context_id,
            method_id=self.method_id,
            seed=self.seed,
            event_index=len(self._events),
            **values,
        )
        self._events.append(event)
        return event

    def validate(self, schema_path: str | Path, expected_target_budget: int | None = None) -> None:
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
        for event in self._events:
            validator.validate(event.to_dict())
        self._validate_semantics(expected_target_budget)

    def write_jsonl(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(event.to_dict(), sort_keys=True) for event in self._events]
        destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def cost_summary(self) -> dict[str, int]:
        return {
            "source_history_observations": sum(event.source_history_access for event in self._events),
            "selection_time_target_observations": sum(event.target_feedback_counted for event in self._events),
            "post_hoc_scoring_accesses": sum(event.post_hoc_access for event in self._events),
            "optimizer_proposals": sum(event.event_type == "proposal" for event in self._events),
            "duplicate_proposals": sum(event.duplicate for event in self._events),
            "recovery_proposals": sum(event.recovery_event for event in self._events),
        }

    def _validate_semantics(self, expected_target_budget: int | None) -> None:
        indices = [event.event_index for event in self._events]
        if indices != list(range(len(self._events))):
            raise ValueError("ledger event indices are not contiguous")
        observed_keys = [
            event.configuration_key
            for event in self._events
            if event.target_feedback_counted
        ]
        if any(key is None for key in observed_keys):
            raise ValueError("target feedback events require configuration keys")
        if len(observed_keys) != len(set(observed_keys)):
            raise ValueError("target feedback contains duplicate configuration keys")
        visible_count = 0
        for event in self._events:
            if event.visible_observation_count_before != visible_count:
                raise ValueError("ledger visible-observation count is not contiguous")
            if event.visible_observation_count_after < event.visible_observation_count_before:
                raise ValueError("ledger visible-observation count decreased")
            expected_after = visible_count + (1 if event.target_feedback_counted else 0)
            if event.visible_observation_count_after != expected_after:
                raise ValueError("ledger visible-observation transition is inconsistent")
            visible_count = expected_after
            if expected_target_budget is not None and visible_count > expected_target_budget:
                raise ValueError("ledger visible-observation count exceeds the target budget")
            if event.post_hoc_access and event.selection_visible:
                raise ValueError("post-hoc scoring cannot be selection-visible")
            if (
                event.post_hoc_access
                and expected_target_budget is not None
                and visible_count != expected_target_budget
            ):
                raise ValueError("post-hoc scoring occurred before the target budget completed")
            if event.event_type in {"proposal", "duplicate_proposal"} and event.objective_values is not None:
                raise ValueError("proposal events cannot contain objective values")
            if event.duplicate and event.target_feedback_counted:
                raise ValueError("duplicate proposals cannot consume target feedback")
            if event.target_feedback_counted and event.event_type != "target_observation":
                raise ValueError("only target-observation events may count target feedback")
            if event.event_type == "target_observation" and not event.target_feedback_counted:
                raise ValueError("target-observation event does not count target feedback")
            if event.target_feedback_counted and event.objective_values is None:
                raise ValueError("target feedback requires objective values")
            if event.recovery_event and event.event_type != "recovery":
                raise ValueError("recovery flag requires a recovery event")
            if event.source_history_access and event.post_hoc_access:
                raise ValueError("one event cannot be source history and post-hoc access")
        if expected_target_budget is not None and len(observed_keys) != expected_target_budget:
            raise ValueError(
                f"ledger contains {len(observed_keys)} target observations; expected {expected_target_budget}"
            )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def aggregate_costs(events: Iterable[LedgerEvent]) -> dict[str, int]:
    event_list = list(events)
    return {
        "source_history_observations": sum(event.source_history_access for event in event_list),
        "selection_time_target_observations": sum(event.target_feedback_counted for event in event_list),
        "post_hoc_scoring_accesses": sum(event.post_hoc_access for event in event_list),
        "optimizer_proposals": sum(event.event_type == "proposal" for event in event_list),
        "duplicate_proposals": sum(event.duplicate for event in event_list),
        "recovery_proposals": sum(event.recovery_event for event in event_list),
    }
