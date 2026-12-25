
import os
from dotenv import load_dotenv

from app.services.research_service import research_question


load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")

if not groq_key or not tavily_key:
    raise ValueError("GROQ_API_KEY and TAVILY_API_KEY are required.")

# Run the complete research workflow.
result = research_question(
    query="What are the benefits and limitations of RAG?",
    llm_api_key=groq_key,
    search_api_key=tavily_key,
    max_results=3,
    search_depth="basic"
)

# Display the selected model.
print(f"\nModel: {result.model}")

# Display the generated report.
print("\nRESEARCH REPORT\n")
print(result.report)

# Display the original source URLs.
print("\nSOURCES\n")

for source in result.sources:
    print(
        f"[{source.source_id}] "
        f"{source.title}\n{source.url}\n"
    )
