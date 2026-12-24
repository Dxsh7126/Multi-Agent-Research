from groq import Groq

from app.providers.base import BaseLLMProvider

class groqProvider(BaseLLMProvider):


    #API key received during initialization instead of directly from .env, this is called dependency injection
    def __init__(self, api_key: str):
        """
        Initialize the groq provider.
        
        Args:
            api_key: A Groq API key supplied at runtime.
        """

        if not api_key or not api_key.strip():
            raise ValueError("Groq API key is required.")

        self.client = Groq(api_key=api_key)

    def generate(self, prompt: str, model: str) -> str:
        """
        Generate a response using Groq.
        """

        completion = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role":"system",
                    "content":("You are a helpful AI research assistant.")
                },
                {
                    "role":"user",
                    "content":prompt
                }
            ],
            temperature=0.3
        )

        content = completion.choices[0].message.content
        return content or ""