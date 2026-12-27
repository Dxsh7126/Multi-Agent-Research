
from app.models.search import SearchResult
from app.utils.source_utils import (
    normalize_url,
    deduplicate_sources,
)


def make_source(source_id: str, url: str):
    """Create a simulated Tavily search result."""

    return SearchResult(
        source_id=source_id,
        title=f"Article {source_id}",
        url=url,
        snippet="Example research content.",
        score=0.86
    )


def test_normalize_tracking_parameters():

    # Create a URL containing a tracking parameter.
    url = "https://example.com/rag/?utm_source=google"

    # Verify tracking parameters and trailing slashes
    # are removed during normalization.
    assert normalize_url(url) == "https://example.com/rag"


def test_duplicate_sources_are_removed():

    # Create three search results with equivalent URLs.
    sources = [
        make_source("S001", "https://example.com/rag"),
        make_source("S002", "https://example.com/rag/"),
        make_source(
            "S003",
            "https://example.com/rag?utm_source=google"
        ),
    ]

    # Deduplicate the search results.
    result = deduplicate_sources(sources)

    # Verify only the first source remains.
    assert len(result) == 1
    assert result[0].source_id == "S001"


def test_distinct_pages_are_preserved():

    # Create two different article pages.
    sources = [
        make_source(
            "S001",
            "https://example.com/rag?page=1"
        ),
        make_source(
            "S002",
            "https://example.com/rag?page=2"
        ),
    ]

    # Run deduplication.
    result = deduplicate_sources(sources)

    # Both pages should remain.
    assert len(result) == 2


def test_source_order_is_preserved():

    # Create three unique sources.
    sources = [
        make_source("S001", "https://example.com/a"),
        make_source("S002", "https://example.com/b"),
        make_source("S003", "https://example.com/c"),
    ]

    # Deduplicate the list.
    result = deduplicate_sources(sources)

    # Verify that original ordering is maintained.
    assert [source.source_id for source in result] == [
        "S001",
        "S002",
        "S003",
    ]
