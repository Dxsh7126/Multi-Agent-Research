
import os
from dotenv import load_dotenv
from app.tools.web_search import search_web
from app.tools.content_extractor import extract_content
load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    raise ValueError("TAVILY_API_KEY is missing.")

# Search for relevant articles.
search_response = search_web(
    query="Retrieval augmented generation explained",
    api_key=api_key,
    max_results=3,
    search_depth="basic"
)

# Process each retrieved source.
for source in search_response.results:

    # Extract readable content.
    try:
        document = extract_content(source)

    except Exception as error:
        print(
        f"\nSource: {source.source_id}\n"
        f"Unexpected extraction error: "
        f"{type(error).__name__}"
    )
        continue

    # Display extraction details.
    print(f"\nSource: {document.source_id}")
    print(f"Title: {document.title}")
    print(f"URL: {document.url}")
    print(f"Success: {document.extraction_success}")
    print(f"Characters: {document.character_count}")

    # Display extracted content when available.
    if document.extraction_success:
        print("\nCONTENT PREVIEW:")
        print(document.content[:500])

    # Display the failure reason otherwise.
    else:
        print(f"Error: {document.error}")

    print("-" * 60)
