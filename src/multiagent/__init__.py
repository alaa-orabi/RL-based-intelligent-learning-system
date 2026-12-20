"""Two-agent environment around LearningEnv (Person 3). See docs/phase2/MULTIAGENT_ENV.md."""
from src.multiagent.env import (
    ASSESSOR, SCHEMA, SPLITS, TUTOR, AgentOutcome, AgentView, MultiAgentEnv, StepResult,
)

__all__ = ["ASSESSOR", "SCHEMA", "SPLITS", "TUTOR", "AgentOutcome", "AgentView", "MultiAgentEnv",
           "StepResult"]
