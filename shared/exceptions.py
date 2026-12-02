"""
Shared exception hierarchy — all agents use these exceptions
so the orchestrator can handle errors consistently.
"""


class AgentError(Exception):
    """Base exception for all agent-related errors."""

    def __init__(
        self,
        message: str,
        *,
        agent: str,
        details: dict | None = None,
    ):
        self.agent = agent
        self.details = details or {}

        super().__init__(message)


class ValidationError(AgentError):
    """
    Raised when the input is invalid or missing
    before calling ServiceNow.
    """

    pass


class ExternalServiceError(AgentError):
    """
    Raised when an external service such as ServiceNow
    fails even after retries.
    """

    def __init__(
        self,
        message: str,
        *,
        agent: str,
        status_code: int | None = None,
        details: dict | None = None,
    ):
        self.status_code = status_code

        super().__init__(
            message,
            agent=agent,
            details=details,
        )


class NotFoundError(AgentError):
    """
    Raised when the requested record does not exist,
    such as a ServiceNow ticket.
    """

    pass