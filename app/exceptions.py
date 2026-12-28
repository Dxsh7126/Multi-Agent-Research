class ExternalServiceError(Exception):
    """A safe, application-level external service error."""

    def __init__(self, message: str, status_code: int =502):

        self.message = message

        self.status_code = status_code

        super().__init__(message)


class SearchServiceError(ExternalServiceError):
    """Raised when the search provider fails"""


    def __init__(self):
        super().__init__(message = "The web search service is unavailable.", status_code = 502)


class LLMServiceError(ExternalServiceError):
    """Raised when the LLM provider fails."""

    def __init__(self):
        super().__init__(message = "The language model service is unavailable.", status_code = 502)

    