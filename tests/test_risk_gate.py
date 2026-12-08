from trading_intelligence.governance.risk_gate import GateStatus, RiskGate


def test_risk_gate_denies_unvalidated_setup() -> None:
    decision = RiskGate().evaluate(validated_setup=False, risk_checks_passed=True)
    assert decision.status is GateStatus.DENIED


def test_foundation_release_never_approves_execution() -> None:
    decision = RiskGate().evaluate(validated_setup=True, risk_checks_passed=True)
    assert decision.status is GateStatus.DENIED
    assert "disabled" in decision.reason
