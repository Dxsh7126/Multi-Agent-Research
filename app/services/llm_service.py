from app.config import get_agent_config
from app.providers.factory import create_provider

def generate_for_agent(agent_name: str, prompt: str, api_key: str)->str:
    """
    Generate a response using an agent's assigned model.
    """

    config = get_agent_config(agent_name)

    provider = create_provider(
        provider_name=config.provider,
        api_key=api_key
    )

    response = provider.generate(
        prompt=prompt,
        model=config.model
    )

    return response