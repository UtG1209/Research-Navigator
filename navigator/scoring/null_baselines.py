"""Null baselines (spec section 6), scored with the same pipeline as every system to calibrate the score."""
from navigator.search.sources import ForbiddenInAgent, in_agent
from navigator.types import Gap


def null_gaps(topic: str, other_topic_gaps: list[Gap]) -> dict[str, list[Gap]]:
    """other_topic: the first 10 gaps of another topic's list. restate_topic: one gap restating the topic name."""
    if in_agent():
        raise ForbiddenInAgent("null_gaps must never run inside the agent process")
    return {"other_topic": other_topic_gaps[:10], "restate_topic": [Gap(text=f"Open problems in {topic}", rank=1)]}
