import re
from app.models.citation import CitationValidationResult

from app.models.evidence import ResearchEvidence


CITATION_PATTERN = re.compile(r"\[(S\d{3,})\]")


def validate_citations(report: str, evidence: list[ResearchEvidence]) -> CitationValidationResult:
    """
    Validate citation identifiers in a research report.
    
    This checks whether cited source IDs exist.
    It does not verify factual support.
    """

    found_citations = CITATION_PATTERN.findall(report)

    cited_ids = list(dict.fromkeys(found_citations))

    available_ids = {item.source_id for item in evidence}

    valid_ids = [source_id for source_id in cited_ids if source_id in available_ids]

    invalid_ids = [source_id for source_id in cited_ids if source_id not in available_ids]

    unused_ids = [item.source_id for item in evidence if item.source_id not in cited_ids]

    has_citations = bool(cited_ids)

    is_valid = has_citations and not invalid_ids

    return CitationValidationResult(
        cited_source_ids=cited_ids,
        valid_citations=valid_ids,
        invalid_citations=invalid_ids,
        unused_source_ids=unused_ids,
        has_citations=has_citations,
        is_valid=is_valid
    )