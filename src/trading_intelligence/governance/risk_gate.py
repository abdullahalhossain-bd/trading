import math
from dataclasses import dataclass
from enum import Enum


class GateStatus(str, Enum):  # noqa: UP042 - retain string-enum compatibility
    APPROVED = "approved"
    DENIED = "denied"


@dataclass(frozen=True)
class GateDecision:
    status: GateStatus
    reason: str


@dataclass(frozen=True)
class ResearchGateDecision:
    """Promotion decision for offline shadow research; never broker permission."""

    status: str
    reasons: tuple[str, ...]
    execution_enabled: bool = False


class RiskGate:
    """Fail-closed execution gate and separate research-only validation gate."""

    def evaluate(self, *, validated_setup: bool, risk_checks_passed: bool) -> GateDecision:
        if not validated_setup:
            return GateDecision(GateStatus.DENIED, "Setup is not validated.")
        if not risk_checks_passed:
            return GateDecision(GateStatus.DENIED, "Risk checks have not passed.")
        return GateDecision(GateStatus.DENIED, "Execution is disabled in the foundation release.")

    def evaluate_research_proposal(
        self,
        *,
        debate_decision: str,
        proposal_direction: str,
        risk_pct: float,
        reward_risk: float,
        checks: dict[str, bool],
        max_risk_pct: float = 1.0,
        minimum_reward_risk: float = 1.5,
    ) -> ResearchGateDecision:
        """Allow only shadow-backtest promotion after independent checks pass."""
        reasons: list[str] = []
        if debate_decision not in {"BULLISH_EDGE", "BEARISH_EDGE"}:
            reasons.append("debate_has_no_directional_edge")
        expected = {"BULLISH_EDGE": "bullish", "BEARISH_EDGE": "bearish"}.get(
            debate_decision
        )
        if expected is not None and proposal_direction != expected:
            reasons.append("proposal_direction_mismatch")
        if proposal_direction not in {"bullish", "bearish"}:
            reasons.append("invalid_proposal_direction")

        numeric = {
            "risk_pct": risk_pct,
            "reward_risk": reward_risk,
            "max_risk_pct": max_risk_pct,
            "minimum_reward_risk": minimum_reward_risk,
        }
        invalid_numeric = False
        for name, value in numeric.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                reasons.append(f"invalid_{name}")
                invalid_numeric = True
        if not invalid_numeric:
            if risk_pct <= 0 or risk_pct > max_risk_pct:
                reasons.append("risk_pct_exceeds_limit")
            if reward_risk < minimum_reward_risk:
                reasons.append("reward_risk_below_minimum")

        required_checks = (
            "mt5_time_verified",
            "spread_within_limit",
            "margin_sufficient",
            "minimum_lot_feasible",
            "shadow_backtest_verified",
        )
        if not isinstance(checks, dict):
            reasons.append("invalid_checks")
        else:
            for name in required_checks:
                if checks.get(name) is not True:
                    reasons.append(name)

        return ResearchGateDecision(
            status="approved_for_shadow_backtest" if not reasons else "blocked",
            reasons=tuple(reasons),
            execution_enabled=False,
        )
