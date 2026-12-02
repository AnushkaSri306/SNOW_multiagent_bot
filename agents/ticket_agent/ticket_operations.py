from shared.schemas.ticket_Schema import (
    TicketRecentRequest,
    TicketSummary,
    TicketListResult,
    TicketCreateRequest,
    TicketStatusRequest,
    TicketCommentRequest,
    TicketResult,
    TicketUpdateRequest,
)

from shared.exceptions import NotFoundError
from .snow_client import ServiceNowClient


# --------------------------------
# Create ticket
# --------------------------------
async def create_ticket(
    request: TicketCreateRequest,
    client: ServiceNowClient
) -> TicketResult:

    fields = {
        "short_description": request.short_description,
        "description": request.description,
    }

    if request.category is not None:
        fields["category"] = request.category

    if request.impact is not None:
        fields["impact"] = request.impact

    if request.urgency is not None:
        fields["urgency"] = request.urgency

    record = await client.create_record(fields)

    return TicketResult(
        status="Success",
        ticket_number=record["number"],
        state=record["state"],
        message=f"Created ticket {record['number']}",
        raw=record,
    )


# --------------------------------
# Check ticket status
# --------------------------------
async def check_status(
    request: TicketStatusRequest,
    client: ServiceNowClient
) -> TicketResult:

    try:
        record = await client.get_record_by_number(
            request.ticket_number
        )

    except NotFoundError:
        return TicketResult(
            status="Failed",
            ticket_number=None,
            state=None,
            message=(
                f"Record not found with "
                f"ticket_number:{request.ticket_number}"
            ),
        )

    return TicketResult(
        status="Success",
        ticket_number=record["number"],
        state=record["state"],
        message=(
            f"Ticket {record['number']} "
            f"is currently {record['state']}"
        ),
    )


# --------------------------------
# Add comment
# --------------------------------
async def add_comment(
    request: TicketCommentRequest,
    client: ServiceNowClient
) -> TicketResult:

    try:
        record = await client.get_record_by_number(
            request.ticket_number
        )

    except NotFoundError:
        return TicketResult(
            status="Failed",
            ticket_number=None,
            state=None,
            message=(
                f"Record not found with "
                f"ticket_number:{request.ticket_number}"
            ),
        )

    updated_record = await client.update_record(
        record["sys_id"],
        {
            "comments": request.comment
        },
    )

    return TicketResult(
        status="Success",
        ticket_number=updated_record["number"],
        state=updated_record["state"],
        message=(
            f"Comment added on "
            f"ticket_number:{request.ticket_number}"
        ),
        raw=updated_record,
    )


# --------------------------------
# Update ticket
# --------------------------------
async def update_ticket(
    request: TicketUpdateRequest,
    client: ServiceNowClient
) -> TicketResult:

    try:
        record = await client.get_record_by_number(
            request.ticket_number
        )

    except NotFoundError:
        return TicketResult(
            status="Failed",
            ticket_number=None,
            state=None,
            message=(
                f"Record not found with "
                f"ticket_number:{request.ticket_number}"
            ),
        )

    update_fields = {}

    if request.short_description is not None:
        update_fields["short_description"] = (
            request.short_description
        )

    if request.description is not None:
        update_fields["description"] = request.description

    if request.category is not None:
        update_fields["category"] = request.category

    if request.impact is not None:
        update_fields["impact"] = request.impact

    if request.urgency is not None:
        update_fields["urgency"] = request.urgency

    if request.state is not None:
        update_fields["state"] = request.state

    updated_record = await client.update_record(
        record["sys_id"],
        update_fields,
    )

    return TicketResult(
        status="Success",
        ticket_number=updated_record["number"],
        state=updated_record["state"],
        message=(
            f"Record updated with "
            f"ticket_number:{request.ticket_number}"
        ),
        raw=updated_record,
    )


# --------------------------------
# Get recent tickets
# --------------------------------
async def get_recent_tickets(
    request: TicketRecentRequest,
    client: ServiceNowClient
) -> TicketListResult:

    records = await client.get_records_by_email(
        request.email,
        request.limit,
    )

    if not records:
        return TicketListResult(
            status="Success",
            tickets=[],
            message=(
                f"No recent tickets found for "
                f"caller_id:{request.email}"
            ),
        )

    summaries = []

    for record in records:

        summaries.append(
            TicketSummary(
                ticket_number=record["number"],
                short_description=record["short_description"],
                state=record["state"],
                priority=record.get("priority"),
            )
        )

    return TicketListResult(
        status="Success",
        tickets=summaries,
        message=(
            f"Found {len(summaries)} recent ticket(s) "
            f"for caller_id:{request.email}"
        ),
    )