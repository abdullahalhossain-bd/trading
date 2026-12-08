from dataclasses import dataclass
from enum import Enum


class GateStatus(str, Enum):  # noqa: UP042 - retain string-enum compatibility
    APPROVED = "approved"
    DENIED = "denied"


@dataclass(frozen=True)
class GateDecision:
    status: GateStatus
    reason: str


class RiskGate:
    """Fail-closed execution gate.

    This foundation implementation always denies execution. It is deliberately not
    connected to a broker. Approval logic will only be added with independently
    tested account, portfolio, data-quality, and governance checks.
    """

    def evaluate(self, *, validated_setup: bool, risk_checks_passed: bool) -> GateDecision:
        if not validated_setup:
            return GateDecision(GateStatus.DENIED, "Setup is not validated.")
        if not risk_checks_passed:
            return GateDecision(GateStatus.DENIED, "Risk checks have not passed.")
        return GateDecision(GateStatus.DENIED, "Execution is disabled in the foundation release.")
