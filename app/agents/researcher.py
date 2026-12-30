from app.tools.web_search import search_web
from app.services.evidence_service import prepare_evidence
from app.utils.source_utils import deduplicate_sources
from app.models.researcher import ResearchTaskResult
from app.utils.source_utils import normalize_url
from app.models.researcher import ProvernanceEvidence, MultiTaskResearchResult
from app.exceptions import SearchServiceError
import httpx

#Calls Tavily using planner's task, deduplicates returned URLs, attempts full page extraction else snippets, returns structured evidence and success indicator
def execute_research_task(task:str,search_api_key:str,max_results:int =5, search_depth: str = "basic") -> ResearchTaskResult:

    if not task.strip():
        raise ValueError("Research task cannot be empty.")

    try:
        search_response = search_web(
        query=task,
        api_key=search_api_key,
        max_results=max_results,
        search_depth=search_depth
    )
    except SearchServiceError:
        raise

    except httpx.HTTPError as exc:
        raise SearchServiceError() from exc

    unique_sources = deduplicate_sources(search_response.results)

    evidence = prepare_evidence(unique_sources)

    usable_count = sum(1 for item in evidence if item.content.strip())

    return ResearchTaskResult(
        task=task,
        evidence=evidence,
        usable_evidence_count=usable_count,
        succeeded=usable_count>0
    )

#Compare 2 evidence items to determine whether the new one should replace the currently stored version.
def is_better_evidence(new_evidence, existing_evidence) -> bool:

    new_usable = bool(new_evidence.content.strip())
    existing_usable = bool(existing_evidence.content.strip())

    if new_usable != existing_usable:
        return new_usable

    new_full_page = (
        new_evidence.extraction_success and new_evidence.evidence_type == "full_page"
    )

    existing_full_page = (
        existing_evidence.extraction_success and existing_evidence.evidence_type == "full_page"
    )

    if new_full_page != existing_full_page:
        return new_full_page

    return len(new_evidence.content.strip()) > len(existing_evidence.content.strip())


def execute_research_plan(tasks: list[str], search_api_key: str, max_results: int = 5, search_depth: str = "basic") -> MultiTaskResearchResult:

    task_results = []
    evidence_by_url = {}

    for task in tasks:
        task_result = execute_research_task(
            task=task,
            search_api_key=search_api_key,
            max_results=max_results,
            search_depth=search_depth
        )

        task_results.append(task_result)

        for item in task_result.evidence:

            normalized_url = normalize_url(item.url)

            if normalized_url in evidence_by_url:

                existing = evidence_by_url[normalized_url]

                if task not in existing.discovered_by_tasks:
                    existing.discovered_by_tasks.append(task)

                if is_better_evidence(item,existing):

                    existing.title = item.title
                    existing.url = item.url
                    existing.content = item.content
                    existing.evidence_type = item.evidence_type
                    existing.extraction_success = item.extraction_success

                #Never create another entry for the same normalized URL.
                continue

            source_id = f"S{len(evidence_by_url) + 1:03d}"

            evidence_by_url[normalized_url] = ProvernanceEvidence(
                source_id=source_id,
                title=item.title,
                url=str(item.url),
                content=item.content,
                evidence_type=item.evidence_type,
                extraction_success=item.extraction_success,
                discovered_by_tasks=[task]
            )


    unique_evidence = list(evidence_by_url.values())

    usable_count = sum(1 for item in unique_evidence if item.content.strip())

    return MultiTaskResearchResult(
        task_results=task_results,
        evidence=unique_evidence,
        usable_evidence_count=usable_count,
        succeeded=usable_count>0,
    )

