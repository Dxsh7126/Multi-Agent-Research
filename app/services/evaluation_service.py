from app.models.citation import CitationValidationResult
from app.models.evidence import ResearchEvidence
from app.models.evaluation import EvidenceQualityMetrics


def safe_ratio(numerator: int, denominator: int) -> float:
    """
    Divide safely, returning zero when the denominator is zero.
    """

    if denominator == 0:
        return 0.0

    return numerator/denominator


def evaluate_evidence_quality(evidence: list[ResearchEvidence], citation_result: CitationValidationResult) -> EvidenceQualityMetrics:
    """
    Evaluate evidence availability and citation structure.

    The input must include all deduplicated ssources, including sources with empty fallback snippets.
    """

    total_sources = len(evidence)

    usable_evidence = [item for item in evidence if item.content.strip()]

    usable_sources = len(usable_evidence)

    full_page_sources = sum(1 for item in usable_evidence if item.evidence_type == "full_page" and item.extraction_success)

    snippet_sources = sum(1 for item in usable_evidence if item.evidence_type == "snippet")

    total_citations = len(citation_result.cited_source_ids)

    valid_citations = len(citation_result.valid_citations)

    usable_source_ids = {item.source_id for item in usable_evidence}

    cited_usable_ids = (set(citation_result.valid_citations) & usable_source_ids)

    evidence_coverage = safe_ratio(usable_sources,total_sources)

    full_page_extraction_rate = safe_ratio(full_page_sources, total_sources)

    citation_validity_rate = safe_ratio(valid_citations, total_citations)

    source_utilization_rate = safe_ratio(len(cited_usable_ids), usable_sources)

    insufficient_evidence = usable_sources == 0

    return EvidenceQualityMetrics(
        total_sources=total_sources,
        usable_sources=usable_sources,
        full_page_sources=full_page_sources,
        snippet_sources=snippet_sources,
        evidence_coverage=evidence_coverage,
        full_page_extraction_rate=full_page_extraction_rate,
        citation_validity_rate=citation_validity_rate,
        source_utilization_rate=source_utilization_rate,
        insufficient_evidence=insufficient_evidence
    )

