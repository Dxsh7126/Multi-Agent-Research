
# Import Python's mocking utilities.
from unittest.mock import patch

# Import the existing search result model.
from app.models.search import SearchResult

# Import the extracted evidence document model.
from app.models.evidence import EvidenceDocument

# Import the function we want to test.
from app.services.evidence_service import prepare_evidence


# Create a reusable fake search result.
def make_source():

    # Return a simulated Tavily result.
    return SearchResult(
        source_id="S001",
        title="RAG Research Article",
        url="https://example.com/rag",
        snippet="Short explanation of RAG.",
        score=0.86
    )


# TEST 1: Prefer full-page content.
def test_full_page_content_is_preferred():

    # Create a simulated search result.
    source = make_source()

    # Simulate successful article extraction.
    extracted_document = EvidenceDocument(
        source_id="S001",
        title=source.title,
        url=source.url,
        content="Detailed explanation of retrieval augmented generation.",
        extraction_success=True,
        character_count=55
    )

    # Replace the actual extractor with a fake result.
    with patch(
        "app.services.evidence_service.extract_content",
        return_value=extracted_document
    ):

        # Prepare evidence without making HTTP requests.
        evidence = prepare_evidence([source])

    # Verify one evidence item was produced.
    assert len(evidence) == 1

    # Verify full-page content was selected.
    assert evidence[0].evidence_type == "full_page"

    # Verify the extracted content was preserved.
    assert evidence[0].content == extracted_document.content

    # Verify extraction is marked successful.
    assert evidence[0].extraction_success is True


# TEST 2: Fall back to search snippets.
def test_snippet_fallback_on_extraction_failure():

    # Create a simulated search result.
    source = make_source()

    # Simulate a website refusing access.
    failed_document = EvidenceDocument(
        source_id="S001",
        title=source.title,
        url=source.url,
        extraction_success=False,
        error="HTTP status 403"
    )

    # Mock the extractor to return a failure.
    with patch(
        "app.services.evidence_service.extract_content",
        return_value=failed_document
    ):

        # Prepare evidence using the fallback.
        evidence = prepare_evidence([source])

    # Verify the search snippet was selected.
    assert evidence[0].content == source.snippet

    # Verify the evidence type.
    assert evidence[0].evidence_type == "snippet"

    # Verify extraction was not falsely marked successful.
    assert evidence[0].extraction_success is False

    # Verify the original failure reason was retained.
    assert evidence[0].extraction_error == "HTTP status 403"


# TEST 3: Empty snippets must not become full-page evidence.
def test_empty_snippet_does_not_claim_success():

    # Create a source without useful snippet text.
    source = make_source()
    source.snippet = ""

    # Simulate unsuccessful extraction.
    failed_document = EvidenceDocument(
        source_id="S001",
        title=source.title,
        url=source.url,
        extraction_success=False,
        error="Connection timed out"
    )

    # Mock the extractor.
    with patch(
        "app.services.evidence_service.extract_content",
        return_value=failed_document
    ):

        # Prepare evidence.
        evidence = prepare_evidence([source])

    # Confirm the source was not marked as full-page evidence.
    assert evidence[0].evidence_type == "snippet"

    # Confirm the text is empty.
    assert evidence[0].content == ""

    # Confirm extraction failed.
    assert evidence[0].extraction_success is False

    # The research service should filter this item out
    # using its existing usable_evidence check.
