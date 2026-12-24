#This file is used so that different providers can be added later if needed and changes are reduced to this file only rather than between the app codes

from app.providers.base import BaseLLMProvider
from app.providers.groq_provider import groqProvider

def create_provider(provider_name: str, api_key: str) -> BaseLLMProvider:
    """
    Create an LLM provider based on its name.
    
    Args:
        provider_name: The provider to initialize.
        api_key: The user's API key.
        
    Returns:
        An instance implementing BaseLLMProvider.
    """

    provider_name = provider_name.strip().lower()

    if provider_name == "groq":
        return groqProvider(api_key=api_key)

    raise ValueError(f"Unsupported LLM provider: {provider_name}")
