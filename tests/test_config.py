import pytest
from app.config import get_agent_config

def test_planner_model():

    config = get_agent_config("planner")
    assert config.provider == "groq"
    assert config.model  == "openai/gpt-oss-120b"

def test_unknown_model():

    with pytest.raises(ValueError):
        get_agent_config("unknown")
