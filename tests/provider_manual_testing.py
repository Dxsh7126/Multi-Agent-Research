import os
from dotenv import load_dotenv


from app.services.llm_service import generate_for_agent

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing.")

response = generate_for_agent(
    agent_name="researcher",
    prompt="Explain retrieval-augmented generation in 3 sentences.",
    api_key=api_key
)

print("Researcher Response: ",response)