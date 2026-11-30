"""Gates the runner applies before a tool runs: the task path denylist and deploy approval.

A gate returns None when the step may proceed, otherwise a `Block` naming the rule, which the
runner records on the step and in the audit log.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from harness.agent.models import RunTask
from harness.policies.actions import Action, RunContext, guard
from harness.policies.code_policy import HIDDEN_NAME
from harness.security.approvals import ApprovalStore, payload_hash


@dataclass(frozen=True)
class Block:
    rule: str
    detail: str  # safe to log: names fields and ids, never paths or tokens

    @property
    def error(self) -> str:
        return f"blocked:{self.rule}"


def check_task_paths(task: RunTask) -> Block | None:
    # allowed roots are enforced by the data tools. An absolute path (e.g. /app/data/x.parquet in
    # a container) is fine here: it must still resolve under an allowed root.
    if HIDDEN_NAME.search(task.data_path):
        return Block("path_policy", "task.data_path matches the denylist")
    return None


def check_deploy_approval(
    approvals: ApprovalStore | None, token: str | None, run_id: str, payload: dict[str, Any]
) -> Block | None:
    """Validate (without consuming) the approval token for exactly this deploy payload."""
    validator = approvals.as_validator(run_id, payload) if approvals is not None else None
    action = Action(type="deploy", approval_token=token, payload_hash=payload_hash(payload))
    decision = guard(action, RunContext(approval_validator=validator))
    if decision.allowed:
        return None
    return Block(decision.rule, f"deploy of model {str(payload.get('model_id'))[:64]}")
