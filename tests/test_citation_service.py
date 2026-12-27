
from app.services.citation_service import validate_citations

from app.models.evidence import ResearchEvidence


def make_evidence(source_id: str) -> ResearchEvidence:
    """Create a simulated evidence document."""

    return ResearchEvidence(
        source_id=source_id,
        title=f"Article {source_id}",
        url=f"https://example.com/{source_id}",
        content="Example supporting evidence.",
        evidence_type="snippet",
        extraction_success=False
    )


def test_all_citations_valid():

    evidence = [
        make_evidence("S001"),
        make_evidence("S002")
    ]

    # Generate a report with valid references.
    report = "RAG retrieves documents [S001]. Search improves grounding [S002]."

    # Validate the report.
    result = validate_citations(report, evidence)

    # Confirm the report passes identifier validation.
    assert result.is_valid is True

    # Confirm no invalid citations were found.
    assert result.invalid_citations == []


def test_hallucinated_citation_detected():

    # Only S001 exists.
    evidence = [make_evidence("S001")]

    # The report incorrectly references S999.
    report = "RAG can improve answers [S999]."

    # Validate the report.
    result = validate_citations(report, evidence)

    # Verify the nonexistent citation is detected.
    assert result.invalid_citations == ["S999"]

    # Verify validation fails.
    assert result.is_valid is False


def test_unused_sources_detected():

    # Prepare three evidence sources.
    evidence = [
        make_evidence("S001"),
        make_evidence("S002"),
        make_evidence("S003")
    ]

    # Reference only S001.
    report = "RAG retrieves relevant information [S001]."

    # Validate the report.
    result = validate_citations(report, evidence)

    # Verify the other sources were not cited.
    assert result.unused_source_ids == ["S002", "S003"]


def test_report_without_citations():

    # Prepare one available source.
    evidence = [make_evidence("S001")]

    # Generate a report without any citations.
    report = "RAG retrieves external knowledge."

    # Validate the report.
    result = validate_citations(report, evidence)

    # Confirm missing citations are detected.
    assert result.has_citations is False

    # Confirm validation fails.
    assert result.is_valid is False


def test_duplicate_citations_count_once():

    # Prepare one evidence source.
    evidence = [make_evidence("S001")]

    # Cite the same source twice.
    report = "RAG retrieves data [S001]. It uses context [S001]."

    # Validate the report.
    result = validate_citations(report, evidence)

    # Verify the source ID appears only once.
    assert result.cited_source_ids == ["S001"]

    # Confirm validation passes.
    assert result.is_valid is True
