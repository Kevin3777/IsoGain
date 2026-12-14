"""Task31-compatible FIFO of natural all-correct training question groups."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class AnchorRecord:
    question_id: str
    request_id: str
    acquisition_step: int
    prompt_token_ids: tuple[int, ...]
    reference_token_ids: tuple[int, ...]
    reward: float = 1.0
    rollout_slot: int = 0


class RollingAnchorBuffer:
    def __init__(self, capacity: int = 16, trajectories_per_question: int = 1):
        if capacity < 1 or trajectories_per_question != 1:
            raise ValueError("Task32 currently supports K>=1 and exactly M=1")
        self.capacity = int(capacity)
        self.trajectories_per_question = int(trajectories_per_question)
        self._records: OrderedDict[str, AnchorRecord] = OrderedDict()

    @staticmethod
    def _correct_rows(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return [r for r in rows if float(r.get("reward", r.get("train_reward", 0.0))) == 1.0
                and bool(r.get("reference_valid", True))
                and bool(r.get("reference_token_ids", r.get("completion_token_ids")))]

    def add_all_correct_group(self, rows: Iterable[Mapping[str, Any]], acquisition_step: int) -> bool:
        """Only full-reward-1 groups are admitted; choose lowest slot deterministically."""
        records = list(rows)
        if not records:
            return False
        qids = {str(r.get("question_id", "")) for r in records}
        if len(qids) != 1 or "" in qids:
            raise ValueError("anchor rows must be exactly one nonempty question group")
        if any(float(r.get("reward", r.get("train_reward", 0.0))) != 1.0 for r in records):
            return False
        eligible = self._correct_rows(records)
        if not eligible:
            return False
        chosen = min(eligible, key=lambda r: (int(r.get("rollout_slot", 0)), str(r.get("request_id", ""))))
        qid = next(iter(qids))
        item = AnchorRecord(
            question_id=qid,
            request_id=str(chosen.get("request_id", f"{qid}:slot{chosen.get('rollout_slot', 0)}")),
            acquisition_step=int(acquisition_step),
            prompt_token_ids=tuple(map(int, chosen.get("prompt_token_ids", ()))),
            reference_token_ids=tuple(map(int, chosen.get("reference_token_ids", chosen.get("completion_token_ids", ())))),
            rollout_slot=int(chosen.get("rollout_slot", 0)),
        )
        # Unique IDs: moving an existing ID to newest position preserves FIFO semantics.
        self._records.pop(qid, None)
        self._records[qid] = item
        while len(self._records) > self.capacity:
            self._records.popitem(last=False)
        return True

    def add_task31_anchor_event(self, event: Mapping[str, Any], acquisition_step: int | None = None) -> bool:
        """Adapt the exact nested anchor event emitted by the Task31 trainer."""
        qid = str(event.get("question_id", ""))
        if not qid or int(event.get("group_correct", -1)) != int(event.get("group_size", -2)):
            return False
        rows = []
        for row in event.get("rollouts", []):
            rows.append({"question_id": qid, "request_id": row.get("request_id", f"{qid}:{row.get('rollout_index', 0)}"),
                         "rollout_slot": row.get("rollout_index", 0), "train_reward": row.get("reward", 0.0),
                         "reference_token_ids": row.get("response_token_ids", ()),
                         "prompt_token_ids": event.get("prompt_token_ids", ())})
        step = int(acquisition_step if acquisition_step is not None else event.get("acquisition_step", event.get("policy_step", 0)))
        return self.add_all_correct_group(rows, step)

    def select(self, current_question_ids: Iterable[str], current_step: int) -> list[dict[str, Any]]:
        excluded = set(map(str, current_question_ids))
        out: list[dict[str, Any]] = []
        for record in self._records.values():
            if record.question_id in excluded:
                continue
            row = asdict(record)
            row["prompt_token_ids"] = list(record.prompt_token_ids)
            row["reference_token_ids"] = list(record.reference_token_ids)
            row["age_steps"] = max(0, int(current_step) - record.acquisition_step)
            out.append(row)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"capacity": self.capacity, "trajectories_per_question": self.trajectories_per_question,
                "records": [{**asdict(r), "reference_token_ids": list(r.reference_token_ids)}
                            for r in self._records.values()]}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "RollingAnchorBuffer":
        obj = cls(int(state["capacity"]), int(state["trajectories_per_question"]))
        for row in state.get("records", []):
            rec = AnchorRecord(str(row["question_id"]), str(row["request_id"]),
                               int(row["acquisition_step"]), tuple(map(int, row.get("prompt_token_ids", ()))),
                               tuple(map(int, row["reference_token_ids"])),
                               float(row.get("reward", 1.0)), int(row.get("rollout_slot", 0)))
            if rec.question_id in obj._records:
                raise ValueError("duplicate question_id in restored anchor buffer")
            obj._records[rec.question_id] = rec
        if len(obj._records) > obj.capacity:
            raise ValueError("restored anchor buffer exceeds capacity")
        return obj

    def __len__(self) -> int:
        return len(self._records)

