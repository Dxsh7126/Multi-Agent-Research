from dataclasses import dataclass

#dataclass is used to create common class methods so we dont have to write the whole class methods with __init__

#frozen=True makes it so that the attributes(provider and model) are immutable after creation.
@dataclass(frozen=True)
class AgentConfig:
    provider: str
    model: str

#Differnt Agent configurations for different agents.

AGENT_CONFIGS = {
    "planner": AgentConfig(
        provider="groq",
        model="openai/gpt-oss-120b"
    ),
    "researcher":AgentConfig(
        provider="groq",
        model="openai/gpt-oss-20b"
    ),
    "analyst":AgentConfig(
            provider="groq",
            model="openai/gpt-oss-120b"
    ),
    "fact_checker":AgentConfig(
            provider="groq",
            model="openai/gpt-oss-120b"
    ),
    "writer":AgentConfig(
            provider="groq",
            model="openai/gpt-oss-20b"
    ),
}

def get_agent_config(agent_name: str) -> AgentConfig:
    """Retrieve the model configuration for an agent."""

    if agent_name not in AGENT_CONFIGS:
        raise ValueError(f"Unknown agent: {agent_name}")

    return AGENT_CONFIGS[agent_name]