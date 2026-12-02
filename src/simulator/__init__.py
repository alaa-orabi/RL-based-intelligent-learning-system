"""Student simulator and training episodes (Person 3).

Public interface for Person 4 / Person 5:

    from src.simulator import LearningEnv, run_episode, PROFILE_NAMES
"""
from src.simulator.config import FINAL_ACTION_ID, SIMULATOR_SCHEMA_VERSION
from src.simulator.demo_policies import FirstEligiblePolicy, GapTargetingDemoPolicy, RandomPolicy
from src.simulator.env import InvalidActionError, LearningEnv, run_episode
from src.simulator.observation import assert_no_hidden_information
from src.simulator.profiles import PROFILE_NAMES, PROFILES, get_profile
from src.simulator.trajectory import read_trajectory, validate_trajectory, write_trajectory

__all__ = [
    "FINAL_ACTION_ID", "SIMULATOR_SCHEMA_VERSION",
    "FirstEligiblePolicy", "GapTargetingDemoPolicy", "RandomPolicy",
    "InvalidActionError", "LearningEnv", "run_episode",
    "assert_no_hidden_information",
    "PROFILE_NAMES", "PROFILES", "get_profile",
    "read_trajectory", "validate_trajectory", "write_trajectory",
]
