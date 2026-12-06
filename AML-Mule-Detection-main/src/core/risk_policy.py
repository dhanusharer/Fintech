"""
src/core/risk_policy.py
Configurable, versioned risk policy parser and tier evaluator.
"""
from pathlib import Path
from typing import Any, Dict
import yaml

from src.core.config import settings
from src.core.exceptions import InvalidRiskPolicyError
from src.core.logging import logger


class RiskPolicy:
    """Evaluates raw model scores into risk tiers based on policy YAML."""

    def __init__(self, policy_path: Path):
        self.policy_path = policy_path
        self._data: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Load and parse the YAML risk policy."""
        if not self.policy_path.exists():
            logger.warning(f"Risk policy not found at {self.policy_path}, using defaults")
            self._data = {
                "version": "1.0.0-fallback",
                "calibrated": False,
                "scoring_model_version": settings.model_version,
                "thresholds": {"critical": 0.85, "high": 0.68, "medium": 0.40, "low": 0.0},
                "rules": {}
            }
            return

        try:
            with open(self.policy_path, "r", encoding="utf-8") as f:
                self._data = yaml.safe_load(f)
            logger.info(f"Loaded risk policy version {self.version} from {self.policy_path.name}")
        except Exception as e:
            raise InvalidRiskPolicyError(f"Failed to load risk policy from {self.policy_path}: {e}")

    @property
    def version(self) -> str:
        return self._data.get("version", "unknown")

    @property
    def is_calibrated(self) -> bool:
        return bool(self._data.get("calibrated", False))

    @property
    def model_version(self) -> str:
        return self._data.get("scoring_model_version", settings.model_version)

    @property
    def thresholds(self) -> Dict[str, float]:
        return self._data.get("thresholds", {"critical": 0.85, "high": 0.68, "medium": 0.40, "low": 0.0})

    @property
    def rules(self) -> Dict[str, Any]:
        return self._data.get("rules", {})

    def evaluate_tier(self, score: float) -> str:
        """Map a numeric risk score (0.0 to 1.0) into a policy risk tier."""
        th = self.thresholds
        if score >= th.get("critical", 0.85):
            return "CRITICAL"
        elif score >= th.get("high", 0.68):
            return "HIGH"
        elif score >= th.get("medium", 0.40):
            return "MEDIUM"
        return "LOW"


risk_policy = RiskPolicy(settings.risk_policy_path)
