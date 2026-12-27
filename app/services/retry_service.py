from collections.abc import Callable
from pydantic import BaseModel
from app.models.citation import CitationValidationResult
from app.models.evidence import ResearchEvidence
from  app.services.citation_service import validate_citations


class CitationRetryResult(BaseModel):

    report: str
    citation_validation: CitationValidationResult
    retries_used: int
    succeeded: bool


def generate_with_citation_retry(prompt: str, evidence: list[ResearchEvidence], generate_fn: Callable[[str],str], max_retries: int = 1) -> CitationRetryResult:

    """
    Generate a report and retry if citation validation fails.
    generate_fn receives a prompt and returns report text.
    """

    if max_retries<0:
        raise ValueError("max_retries cannot be negative")

    #Generate inital research report
    report = generate_fn(prompt)

    validation = validate_citations(
        report=report,
        evidence=evidence,
    )

    retries_used = 0

    #Retry only while validation fails and retries remain
    while not validation.is_valid and retries_used < max_retries:
        retry_prompt = f"""
{prompt}

PREVIOUS REPORT:
{report}

CITATION VALIDATION FEEDBACK:
Invalid citation IDs: {validation.invalid_citations}
No citations detected: {not validation.has_citations}

Revise the previous report using only the provided evidence.

MANDATORY:
- Cite evidence-backed claims using exact source IDs
  such as [S001].
- Do not invent source IDs.
- Do not use numeric references like [1].
- Preserve factual accuracy.
- If evidence is insufficient, say so explicitly.
- Return the complete corrected report.
"""

        report = generate_fn(retry_prompt)

        #Validate revised report
        validation = validate_citations(
            report=report,
            evidence=evidence
        )

        retries_used += 1


    return CitationRetryResult(
        report=report,
        citation_validation=validation,
        retries_used=retries_used,
        succeeded=validation.is_valid
    )
