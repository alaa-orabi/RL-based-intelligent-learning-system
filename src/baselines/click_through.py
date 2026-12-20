"""Negative control: click every accessible lesson; revisit the first practice form."""


def click_through(observation):
    actions = observation["eligible_actions"]
    if "FINAL001" in actions:
        return "FINAL001"
    return next((a for a in actions if a.startswith("ACT-L-")), actions[0])
