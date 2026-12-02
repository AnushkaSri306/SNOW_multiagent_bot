from langchain_core.tools import StructuredTool

from shared.schemas.ticket_Schema import (
    TicketCreateRequest,
    TicketStatusRequest,
    TicketCommentRequest,
    TicketUpdateRequest,
    TicketRecentRequest,
)

from .ticket_operations import (
    create_ticket,
    check_status,
    add_comment,
    update_ticket,
    get_recent_tickets,
)

from .snow_client import ServiceNowClient


def build_ticket_tools(client: ServiceNowClient):

    # --------------------------------
    # Create ticket
    # --------------------------------
    async def create_ticket_tool(**kwargs):

        data = TicketCreateRequest(**kwargs)

        result = await create_ticket(
            data,
            client
        )

        return result.model_dump(
            exclude={"raw"}
        )

    create_tool = StructuredTool.from_function(
        coroutine=create_ticket_tool,
        name="create_ticket",
        description=(
            "Create a new ServiceNow incident ticket. "
            "Use this only when the user explicitly asks "
            "to create a ticket."
        ),
        args_schema=TicketCreateRequest,
        handle_validation_error=True,
    )

    # --------------------------------
    # Check status
    # --------------------------------
    async def check_status_tool(**kwargs):

        data = TicketStatusRequest(**kwargs)

        result = await check_status(
            data,
            client
        )

        return result.model_dump(
            exclude={"raw"}
        )

    status_tool = StructuredTool.from_function(
        coroutine=check_status_tool,
        name="check_status",
        description=(
            "Check the current status/state of an existing "
            "ServiceNow incident. Use this when the user "
            "asks for the status of a specific ticket."
        ),
        args_schema=TicketStatusRequest,
        handle_validation_error=True,
    )

    # --------------------------------
    # Add comment
    # --------------------------------
    async def add_comment_tool(**kwargs):

        data = TicketCommentRequest(**kwargs)

        result = await add_comment(
            data,
            client
        )

        return result.model_dump(
            exclude={"raw"}
        )

    comment_tool = StructuredTool.from_function(
        coroutine=add_comment_tool,
        name="add_comment",
        description=(
            "Add a comment to an existing ServiceNow "
            "incident. Use this only when the user explicitly "
            "asks to add a comment."
        ),
        args_schema=TicketCommentRequest,
        handle_validation_error=True,
    )

    # --------------------------------
    # Update ticket
    # --------------------------------
    async def update_ticket_tool(**kwargs):

        data = TicketUpdateRequest(**kwargs)

        result = await update_ticket(
            data,
            client
        )

        return result.model_dump(
            exclude={"raw"}
        )

    update_tool = StructuredTool.from_function(
        coroutine=update_ticket_tool,
        name="update_ticket",
        description=(
            "Update one or more fields of an existing "
            "ServiceNow incident. Use this only when the "
            "user explicitly asks to modify the ticket."
        ),
        args_schema=TicketUpdateRequest,
        handle_validation_error=True,
    )

    # --------------------------------
    # Get recent tickets
    # --------------------------------
    async def recent_ticket_tool(**kwargs):

        data = TicketRecentRequest(**kwargs)

        result = await get_recent_tickets(
            data,
            client
        )

        return result.model_dump(
            exclude={"raw"}
        )

    recent_tool = StructuredTool.from_function(
        coroutine=recent_ticket_tool,
        name="get_recent_tickets",
        description=(
            "Get the user's recent ServiceNow incident "
            "tickets using their email address."
        ),
        args_schema=TicketRecentRequest,
        handle_validation_error=True,
    )

    return [
        create_tool,
        status_tool,
        update_tool,
        recent_tool,
        comment_tool,
    ]