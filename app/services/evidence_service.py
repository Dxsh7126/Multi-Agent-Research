
from app.models.evidence import ResearchEvidence
from app.models.search import SearchResult
from app.tools.content_extractor import extract_content


def prepare_evidence(
    sources: list[SearchResult]
) -> list[ResearchEvidence]:
    """
    Convert search results into research-ready evidence.

    Prefer full-page content when extraction succeeds.
    Otherwise, use the search snippet.
    """

    # Store the prepared evidence here.
    evidence_items = []

    # Process each search result.
    for source in sources:

        # Attempt to retrieve full-page content.
        document = extract_content(source)

        # Use the full-page content if available.
        if document.extraction_success and document.content.strip():

            evidence = ResearchEvidence(
                source_id=source.source_id,
                title=source.title,
                url=source.url,
                content=document.content,
                evidence_type="full_page",
                extraction_success=True
            )

        # Otherwise, fall back to the search snippet.
        else:

            evidence = ResearchEvidence(
                source_id=source.source_id,
                title=source.title,
                url=source.url,
                content=source.snippet,
                evidence_type="snippet",
                extraction_success=False,
                extraction_error=document.error
            )

        # Add the prepared evidence.
        evidence_items.append(evidence)

    # Return all prepared evidence.
    return evidence_items
