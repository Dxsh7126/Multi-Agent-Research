import ipaddress
from urllib.parse import urlsplit
import httpx
import trafilatura

from app.models.evidence import EvidenceDocument
from app.models.search import SearchResult

MAX_HTML_BYTES = 2_000_000
#Limit for the content
MAX_CONTENT_CHARS = 15_000


#SSRF(Server Side Request Forgery) its when an attacker tricks a server into making requests to internal network resources
def validate_public_url(url: str) -> None:
    """
    Perform preliminary URL checks before retrieval.
    This is not a complete SSRF defence.
    """

    parsed = urlsplit(url)

    if parsed.scheme != "https":
        raise ValueError("Only HTTPS URLs are supported.")

    hostname = parsed.hostname

    if not hostname:
        raise ValueError("URL has no hostname.")

    if parsed.username or parsed.password:
        raise ValueError("URL credentials are not allowed.")

    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid URL port.")

    if port not in (None, 443):
        raise ValueError("Only HTTPS port 443 is allowed")

    #Reject localhost and common internal DNS names
    hostname = hostname.rstrip(".").lower()

    if hostname == "localhost" or hostname.endswith(".localhost") or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise ValueError("Internal hostnames are not allowed.")

    #Reject IP literals, including private IP addresses
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise ValueError("IP address URLs are not allowed.")


def extract_content(source: SearchResult) -> EvidenceDocument:
    """
    Download and extract readable content from a source.
    """

    try:
        validate_public_url(source.url)

        with httpx.Client(
            timeout=15.0,

            follow_redirects=False,
            trust_env=False,
        ) as client:

            #Stream response so we can limit its size sso we dont download an unlimited webpage into memory
            with client.stream(
                "GET",
                source.url,
                headers={
                    "User-Agent":"Multi-Agent-Research/0.3"
                }
            ) as response:

                if 300 <= response.status_code < 400:
                    raise ValueError(f"Redirect not followed (HTTP {response.status_code})")

                response.raise_for_status()
                
                #Accept only HTML content
                content_type = response.headers.get("content-type","").lower()

                if "text/html" not in content_type:
                    raise ValueError("The source is not an HTML page.")

                chunks=[]
                total_bytes=0

                for chunk in response.iter_bytes():

                    total_bytes+=len(chunk)

                    if total_bytes>MAX_HTML_BYTES:
                        raise ValueError("Webpage exceeds the size limit.")

                    chunks.append(chunk)

                #Decode HTML using the response encoding
                html = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")

        extracted_text = trafilatura.extract(html)

        if not extracted_text:
            raise ValueError("No readable article text found")

        content = extracted_text[:MAX_CONTENT_CHARS]

        return EvidenceDocument(
            source_id=source.source_id,
            title=source.title,
            url=source.url,
            content=content,
            extraction_success=True,
            character_count=len(content)
        )

    except httpx.HTTPStatusError as error:
    
            status_code = error.response.status_code
            return EvidenceDocument(
                source_id=source.source_id,
                title=source.title,
                url=source.url,
                extraction_success=False,
                error=f"HTTP status {status_code}"
            )
    
    except httpx.ConnectTimeout:

        return EvidenceDocument(
            source_id=source.source_id,
            title=source.title,
            url=source.url,
            extraction_success=False,
            error="Connection timed out"
        )

    
    except (ValueError, httpx.HTTPError) as error:

        return EvidenceDocument(
            source_id=source.source_id,
            title=source.title,
            url=source.url,
            extraction_success=False,
            error=type(error).__name__
        )