
import pytest
from app.services.evaluation_service import evaluate_evidence_quality, safe_ratio

from app.models.evidence import ResearchEvidence
from app.models.citation import CitationValidationResult


def make_evidence(
    source_id: str,
    evidence_type: str,
    content: str,
    extraction_success: bool
) -> ResearchEvidence:

    # Construct a simulated evidence source.
    return ResearchEvidence(
        source_id=source_id,
        title=f"Article {source_id}",
        url=f"https://example.com/{source_id}",
        content=content,
        evidence_type=evidence_type,
        extraction_success=extraction_success
    )


def test_safe_ratio_with_zero_denominator():

    # Division by zero should not crash.
    assert safe_ratio(5, 0) == 0.0


def test_evidence_quality_metrics():

    # Create four deduplicated sources.
    evidence = [
        make_evidence(
            "S001", "full_page", "Detailed article", True
        ),
        make_evidence(
            "S002", "full_page", "Another article", True
        ),
        make_evidence(
            "S003", "snippet", "Search snippet", False
        ),
        make_evidence(
            "S004", "snippet", "", False
        ),
    ]

    # Simulate a report citing two valid sources
    # and one nonexistent source.
    citations = CitationValidationResult(
        cited_source_ids=["S001", "S003", "S999"],
        valid_citations=["S001", "S003"],
        invalid_citations=["S999"],
        unused_source_ids=["S002"],
        has_citations=True,
        is_valid=False
    )

    # Evaluate the evidence.
    metrics = evaluate_evidence_quality(
        evidence,
        citations
    )

    # Three out of four sources have usable text.
    assert metrics.evidence_coverage == pytest.approx(0.75)

    # Two out of four sources were fully extracted.
    assert metrics.full_page_extraction_rate == pytest.approx(0.5)

    # Two out of three citation IDs are valid.
    assert metrics.citation_validity_rate == pytest.approx(2 / 3)

    # Two out of three usable sources were cited.
    assert metrics.source_utilization_rate == pytest.approx(2 / 3)

    # Verify source counts.
    assert metrics.total_sources == 4
    assert metrics.usable_sources == 3
    assert metrics.full_page_sources == 2
    assert metrics.snippet_sources == 1

    # There is usable evidence available.
    assert metrics.insufficient_evidence is False


def test_empty_evidence():

    # No evidence was retrieved.
    evidence = []

    # No citations were generated.
    citations = CitationValidationResult()

    # Evaluate the empty input.
    metrics = evaluate_evidence_quality(
        evidence,
        citations
    )

    # All ratios should safely return zero.
    assert metrics.evidence_coverage == 0.0
    assert metrics.full_page_extraction_rate == 0.0
    assert metrics.citation_validity_rate == 0.0
    assert metrics.source_utilization_rate == 0.0

    # The report should be flagged.
    assert metrics.insufficient_evidence is True


def test_all_sources_are_snippets():

    # Create two snippet-only sources.
    evidence = [
        make_evidence(
            "S001", "snippet", "Snippet one", False
        ),
        make_evidence(
            "S002", "snippet", "Snippet two", False
        ),
    ]

    # Simulate both sources being cited.
    citations = CitationValidationResult(
        cited_source_ids=["S001", "S002"],
        valid_citations=["S001", "S002"],
        invalid_citations=[],
        unused_source_ids=[],
        has_citations=True,
        is_valid=True
    )

    # Calculate the evaluation metrics.
    metrics = evaluate_evidence_quality(
        evidence,
        citations
    )

    # Both sources contain usable text.
    assert metrics.evidence_coverage == 1.0

    # Neither source was fully extracted.
    assert metrics.full_page_extraction_rate == 0.0

    # Both available sources were cited.
    assert metrics.source_utilization_rate == 1.0

    # All citation identifiers were valid.
    assert metrics.citation_validity_rate == 1.0
