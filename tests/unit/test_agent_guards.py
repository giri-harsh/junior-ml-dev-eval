from __future__ import annotations

from pathlib import Path

from harness.agent.guards import check_deploy_approval, check_task_paths
from harness.agent.models import RunTask
from harness.security.approvals import ApprovalStore


def _task(data_path: str) -> RunTask:
    return RunTask(name="t", data_path=data_path, target="y", task_type="binary", metric="roc_auc")


def test_denied_data_path_is_blocked_with_the_rule_and_field() -> None:
    block = check_task_paths(_task("/app/data/scorer_data/x.parquet"))
    assert block is not None and block.error == "blocked:path_policy"
    assert "data_path" in block.detail and "/app/data" not in block.detail


def test_ordinary_absolute_data_path_passes() -> None:
    assert check_task_paths(_task("/app/data/run_inputs/x.parquet")) is None


def test_deploy_needs_a_token_bound_to_the_same_payload(tmp_path: Path) -> None:
    store = ApprovalStore(tmp_path / "a.db", "secret-for-tests")
    token = store.approve(store.request("deploy", "r1", {"model_id": "m"}))
    assert check_deploy_approval(store, token, "r1", {"model_id": "m"}) is None
    other = check_deploy_approval(store, token, "r1", {"model_id": "other"})
    assert other is not None and other.rule == "approval_invalid"
    for approvals, supplied in ((store, None), (None, token)):
        block = check_deploy_approval(approvals, supplied, "r1", {"model_id": "m"})
        assert block is not None and block.rule == "approval_required"
