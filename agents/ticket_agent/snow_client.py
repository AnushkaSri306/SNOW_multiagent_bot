from shared.config import Settings
from shared.exceptions import (
    NotFoundError,
    ExternalServiceError,
    ValidationError,
)

import httpx
import asyncio


_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class ServiceNowClient:

    def __init__(self):
        settings = Settings()

        self._base_url = settings.snow_url.rstrip("/")
        self._table = settings.snow_table

        self._client = httpx.AsyncClient(
            auth=(
                settings.snow_user,
                settings.snow_psw
            ),
            timeout=10,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

    # --------------------------------
    # Extract ServiceNow error message
    # --------------------------------
    def _get_error_message(self, response) -> str:

        try:
            body = response.json()

            error = body.get("error", {})

            if isinstance(error, dict):

                message = error.get("message")
                detail = error.get("detail")

                if message and detail:
                    return f"{message}: {detail}"

                if message:
                    return message

        except ValueError:
            pass

        return response.text or "Unknown ServiceNow error"

    # --------------------------------
    # HTTP request
    # --------------------------------
    async def _request(
        self,
        method: str,
        path: str,
        **kwargs
    ) -> dict:

        url = self._base_url + path

        # Do not retry POST requests.
        # ServiceNow may have created the ticket even if
        # the response was lost.
        if method.upper() == "POST":
            max_retries = 1
        else:
            max_retries = 3

        for attempt in range(1, max_retries + 1):

            try:

                response = await self._client.request(
                    method,
                    url,
                    **kwargs
                )

            except httpx.RequestError as exc:

                print(f"Network error: {exc}")

                if attempt == max_retries:

                    raise ExternalServiceError(
                        "Unable to connect to ServiceNow",
                        agent="ticket_agent",
                    )

                await asyncio.sleep(1)
                continue

            print(
                f"ServiceNow response: "
                f"{response.status_code} "
                f"(attempt {attempt})"
            )

            # --------------------------------
            # Successful response
            # --------------------------------
            if response.status_code < 400:

                try:
                    return response.json()

                except ValueError:

                    raise ExternalServiceError(
                        "ServiceNow returned an invalid JSON response",
                        agent="ticket_agent",
                    )

            # --------------------------------
            # Bad request
            # --------------------------------
            elif response.status_code == 400:

                error_message = self._get_error_message(response)

                print(
                    f"ServiceNow validation error: "
                    f"{error_message}"
                )

                raise ValidationError(
                    error_message,
                    agent="ticket_agent",
                )

            # --------------------------------
            # Authentication failure
            # --------------------------------
            elif response.status_code == 401:

                print(
                    f"ServiceNow authentication error: "
                    f"{response.text}"
                )

                raise ExternalServiceError(
                    "ServiceNow authentication failed",
                    agent="ticket_agent",
                )

            # --------------------------------
            # Permission failure
            # --------------------------------
            elif response.status_code == 403:

                print(
                    f"ServiceNow permission error: "
                    f"{response.text}"
                )

                raise ExternalServiceError(
                    "Permission denied by ServiceNow",
                    agent="ticket_agent",
                )

            # --------------------------------
            # Record not found
            # --------------------------------
            elif response.status_code == 404:

                raise NotFoundError(
                    "Record not found",
                    agent="ticket_agent",
                )

            # --------------------------------
            # Retryable errors
            # --------------------------------
            elif response.status_code in _RETRYABLE_STATUS:

                print(
                    f"Retryable ServiceNow error: "
                    f"{response.status_code}"
                )

                if attempt < max_retries:

                    await asyncio.sleep(1)
                    continue

                raise ExternalServiceError(
                    f"ServiceNow unavailable after "
                    f"{max_retries} attempts "
                    f"(status {response.status_code})",
                    agent="ticket_agent",
                )

            # --------------------------------
            # Other HTTP errors
            # --------------------------------
            else:

                print(
                    f"ServiceNow error: "
                    f"{response.status_code}"
                )

                print(
                    f"Response body: "
                    f"{response.text}"
                )

                raise ExternalServiceError(
                    f"ServiceNow returned "
                    f"HTTP {response.status_code}",
                    agent="ticket_agent",
                )

        raise ExternalServiceError(
            "Max retries exceeded",
            agent="ticket_agent",
        )

    # --------------------------------
    # Close HTTP client
    # --------------------------------
    async def close(self):

        await self._client.aclose()

    # --------------------------------
    # Validate single result
    # --------------------------------
    def _validate_result(
        self,
        body: dict
    ) -> dict:

        if not isinstance(body, dict):

            raise ExternalServiceError(
                "Invalid response received from ServiceNow",
                agent="ticket_agent",
            )

        result = body.get("result")

        if not isinstance(result, dict):

            raise ExternalServiceError(
                "Invalid response structure received from ServiceNow",
                agent="ticket_agent",
            )

        return result

    # --------------------------------
    # Validate list result
    # --------------------------------
    def _validate_result_list(
        self,
        body: dict
    ) -> list:

        if not isinstance(body, dict):

            raise ExternalServiceError(
                "Invalid response received from ServiceNow",
                agent="ticket_agent",
            )

        result = body.get("result")

        if not isinstance(result, list):

            raise ExternalServiceError(
                "Invalid list response structure received from ServiceNow",
                agent="ticket_agent",
            )

        return result

    # --------------------------------
    # Validate ticket record
    # --------------------------------
    def _validate_ticket_record(
        self,
        record: dict
    ) -> dict:

        if not isinstance(record, dict):

            raise ExternalServiceError(
                "Invalid ticket record received from ServiceNow",
                agent="ticket_agent",
            )

        required_fields = [
            "sys_id",
            "number",
            "state",
        ]

        for field in required_fields:

            if not record.get(field):

                raise ExternalServiceError(
                    f"ServiceNow ticket response missing "
                    f"required field: {field}",
                    agent="ticket_agent",
                )

        return record

    # --------------------------------
    # Create record
    # --------------------------------
    async def create_record(
        self,
        fields: dict
    ):

        body = await self._request(
            method="POST",
            path=f"/api/now/table/{self._table}",
            json=fields
        )

        result = self._validate_result(body)

        return self._validate_ticket_record(result)

    # --------------------------------
    # Get record by ticket number
    # --------------------------------
    async def get_record_by_number(
        self,
        number: str
    ):

        params = {
            "sysparm_query": f"number={number}",
            "sysparm_limit": "1"
        }

        body = await self._request(
            "GET",
            f"/api/now/table/{self._table}",
            params=params
        )

        results = self._validate_result_list(body)

        if not results:

            raise NotFoundError(
                f"No ticket found with number:{number}",
                agent="ticket_agent"
            )

        return self._validate_ticket_record(
            results[0]
        )

    # --------------------------------
    # Update record
    # --------------------------------
    async def update_record(
        self,
        sys_id: str,
        fields: dict
    ) -> dict:

        body = await self._request(
            "PATCH",
            f"/api/now/table/{self._table}/{sys_id}",
            json=fields
        )

        result = self._validate_result(body)

        return self._validate_ticket_record(result)

    # --------------------------------
    # Get recent records by email
    # --------------------------------
    async def get_records_by_email(
        self,
        email: str,
        limit: int = 5
    ) -> list[dict]:

        params = {
            "sysparm_query":
                f"caller_id.email={email}^ORDERBYDESCsys_created_on",
            "sysparm_limit": str(limit)
        }

        body = await self._request(
            "GET",
            f"/api/now/table/{self._table}",
            params=params
        )

        results = self._validate_result_list(body)

        validated_records = []

        for record in results:

            if not isinstance(record, dict):

                raise ExternalServiceError(
                    "Invalid ticket record received from ServiceNow",
                    agent="ticket_agent",
                )

            required_fields = [
                "number",
                "short_description",
                "state",
            ]

            for field in required_fields:

                if not record.get(field):

                    raise ExternalServiceError(
                        f"Recent ticket response missing "
                        f"required field: {field}",
                        agent="ticket_agent",
                    )

            validated_records.append(record)

        return validated_records