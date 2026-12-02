from pydantic import (
    BaseModel,
    Field,
    model_validator,
    field_validator,
    EmailStr,
)
from typing import Literal
import re


# --------------------------------
# Common types
# --------------------------------

TicketCategory = Literal[
    "software",
    "hardware",
    "network",
    "password_reset",
    "inquiry",
    "database",
]

TicketState = Literal[
    "New",
    "In Progress",
    "On Hold",
    "Resolved",
    "Closed",
    "Canceled",
]

ResultStatus = Literal[
    "Success",
    "Failed",
]


# --------------------------------
# Create ticket
# --------------------------------

class TicketCreateRequest(BaseModel):

    short_description: str = Field(
        ...,
        min_length=1,
        description="Short description of the ticket",
    )

    description: str = Field(
        "",
        description="Detailed description",
    )

    category: TicketCategory | None = Field(
        None,
        description="Category of the ticket",
    )

    impact: str | None = Field(
        None,
        pattern=r"^[1-3]$",
        description="Impact: 1 (High), 2 (Medium), 3 (Low)",
    )

    urgency: str | None = Field(
        None,
        pattern=r"^[1-3]$",
        description="Urgency: 1 (High), 2 (Medium), 3 (Low)",
    )

    @field_validator("short_description", "description")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if value and sum(c.isalpha() for c in value) < 3:
            raise ValueError(
                "Text must contain at least 3 letters"
            )

        return value

    @model_validator(mode="after")
    def validate_impact_urgency(self):

        if (self.impact is None) != (self.urgency is None):
            raise ValueError(
                "Impact and urgency must be provided together"
            )

        return self


# --------------------------------
# Update ticket
# --------------------------------

class TicketUpdateRequest(BaseModel):

    ticket_number: str = Field(
        ...,
        description="Ticket number of the ticket to be updated",
    )

    short_description: str | None = Field(
        None,
        description="Short description of the ticket to be updated",
    )

    description: str | None = Field(
        None,
        description="Description of the ticket to be updated",
    )

    state: TicketState | None = Field(
        None,
        description="State of the ticket to update",
    )

    category: TicketCategory | None = Field(
        None,
        description="Category of the ticket to be updated",
    )

    impact: str | None = Field(
        None,
        pattern=r"^[1-3]$",
        description="Impact of the ticket to be updated",
    )

    urgency: str | None = Field(
        None,
        pattern=r"^[1-3]$",
        description="Urgency of the ticket to be updated",
    )

    @field_validator("ticket_number")
    @classmethod
    def validate_ticket_number(cls, value):

        value = value.strip().upper()

        if not re.fullmatch(r"INC\d{7}", value):
            raise ValueError(
                "Invalid ticket number. "
                "Expected format like INC0010005"
            )

        return value

    @field_validator("short_description", "description")
    @classmethod
    def validate_text(cls, value):

        if value is not None:

            value = value.strip()

            if not value:
                raise ValueError(
                    "Text cannot be empty"
                )

            if sum(c.isalpha() for c in value) < 3:
                raise ValueError(
                    "Text must contain at least 3 letters"
                )

        return value

    @model_validator(mode="after")
    def validate_update(self):

        # At least one field must be provided
        if (
            self.short_description is None
            and self.description is None
            and self.category is None
            and self.state is None
            and self.impact is None
            and self.urgency is None
        ):
            raise ValueError(
                "At least one field must be provided for update"
            )

        # Impact and urgency must be provided together
        if (self.impact is None) != (self.urgency is None):
            raise ValueError(
                "Impact and urgency must be provided together"
            )

        return self


# --------------------------------
# Check ticket status
# --------------------------------

class TicketStatusRequest(BaseModel):

    ticket_number: str = Field(
        ...,
        description="Ticket number of the ticket to check status",
    )

    @field_validator("ticket_number")
    @classmethod
    def validate_ticket_number(cls, value):

        value = value.strip().upper()

        if not re.fullmatch(r"INC\d{7}", value):
            raise ValueError(
                "Invalid ticket number. "
                "Expected format like INC0010005"
            )

        return value


# --------------------------------
# Add comment
# --------------------------------

class TicketCommentRequest(BaseModel):

    ticket_number: str = Field(
        ...,
        description="Ticket number of the ticket to add comment",
    )

    comment: str = Field(
        ...,
        description="Comment to be added",
    )

    @field_validator("ticket_number")
    @classmethod
    def validate_ticket_number(cls, value):

        value = value.strip().upper()

        if not re.fullmatch(r"INC\d{7}", value):
            raise ValueError(
                "Invalid ticket number. "
                "Expected format like INC0010005"
            )

        return value

    @field_validator("comment")
    @classmethod
    def validate_comment(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Comment cannot be empty"
            )

        if sum(c.isalpha() for c in value) < 3:
            raise ValueError(
                "Comment must contain at least 3 letters"
            )

        return value


# --------------------------------
# Ticket operation result
# --------------------------------

class TicketResult(BaseModel):

    status: ResultStatus = Field(
        ...,
        description="Success or Failed",
    )

    ticket_number: str | None = Field(
        None,
        description="Ticket number based on request",
    )

    state: str | None = Field(
        None,
        description="Current state of the ticket",
    )

    message: str = Field(
        ...,
        description="Result message",
    )

    raw: dict | None = Field(
        None,
        description="Raw ServiceNow response",
    )


# --------------------------------
# Recent tickets request
# --------------------------------

class TicketRecentRequest(BaseModel):

    email: EmailStr = Field(
        ...,
        description="User email ID whose tickets are to be fetched",
    )

    limit: int = Field(
        5,
        ge=1,
        le=50,
        description="Number of recent tickets to return",
    )


# --------------------------------
# Recent ticket summary
# --------------------------------

class TicketSummary(BaseModel):

    ticket_number: str

    short_description: str

    state: str

    priority: str | None = None


# --------------------------------
# Recent tickets result
# --------------------------------

class TicketListResult(BaseModel):

    status: ResultStatus = Field(
        ...,
        description="Success or Failed",
    )

    tickets: list[TicketSummary] = Field(
        default_factory=list
    )

    message: str = Field(
        ...
    )