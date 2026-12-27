from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
from app.models.search import SearchResult

#These are the parameters in a URL that tell where a user has visted from, they all can lead to the same page but just have come from different places
TRACKNG_PARAMETERS = {"fbclid","gclid","msclkid"}


def normalize_url(url: str) -> str:
    """
    Normalize a URL for duplicate detection.
    
    This is a conservative normalizatiion function.
    It does not attempt to determine whether different.
    URLss contain identical article content.
    """

    parsed = urlsplit(str(url))

    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()

    port = parsed.port

    if port and not (scheme == "https" and port == 443) or (scheme == "http" and port == 80):
        hostname = f"{hostname}:{port}"


    path = parsed.path.rstrip("/") or "/"

    #Extract query params.
    parameters = parse_qsl(parsed.query, keep_blank_values=True)

    #Remove recognized tracking params.
    filtered_parameters = [(key,value) for key, value in parameters if not key.lower().startswith("utm_") and key.lower() not in TRACKNG_PARAMETERS]

    filtered_parameters.sort()

    query = urlencode(filtered_parameters)

    return urlunsplit((scheme,hostname,path,query,""))


def deduplicate_sources(sources: list[SearchResult]) -> list[SearchResult]:
    """
    Remove duplicate search results by normalized URL.
    
    Keep the first occurrence and preserver result order.
    """

    seen_urls = set()

    unique_sources = []

    for source in sources:
        normalized = normalize_url(source.url)
        
        #Skip sources already seen
        if normalized in seen_urls:
            continue

        #Mark URL as seen
        seen_urls.add(normalized)

        #Preserve og search result
        unique_sources.append(source)

    return unique_sources