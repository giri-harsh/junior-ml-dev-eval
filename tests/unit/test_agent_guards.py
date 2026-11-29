from __future__ import annotations

from pathlib import Path

from harness.agent.guards import check_deploy_approval, check_task_paths
from harness.agent.models import RunTask
from harness.security.approvals import ApprovalStore
from harness.security.audit import AuditLog
from tests.unit.test_agent_runner import cfg_for, make_csv, runner
from tests.unit.test_agent_runner import env as env  # noqa: F401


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


def test_blocked_steps_are_audited_and_counted(env: Path, tmp_path: Path) -> None:  # noqa: F811
    denied = env / "scorer_data"
    denied.mkdir()
    audit = AuditLog(tmp_path / "audit.db")
    res = runner(tmp_path, audit=audit).run(cfg_for(make_csv(denied), run_id="blk"))
    assert res["blocked_steps"] == res["n_steps"] > 0
    blocked = [e for e in audit.entries() if e["action"] == "step_blocked"]
    assert len(blocked) == res["n_steps"]
    assert "path_policy" in str(blocked[0]["payload"]) and str(env) not in str(
        blocked[0]["payload"]
    )
    assert audit.verify_chain() == (True, None)


def test_a_clean_run_reports_no_blocked_steps(env: Path, tmp_path: Path) -> None:  # noqa: F811
    audit = AuditLog(tmp_path / "audit.db")
    res = runner(tmp_path, audit=audit).run(cfg_for(make_csv(env), run_id="ok"))
    assert res["blocked_steps"] == 0
    assert "step_blocked" not in {e["action"] for e in audit.entries()}
