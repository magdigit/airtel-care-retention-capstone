
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    rows = []
    page = 1
    api_calls = 0
    pages_with_data = 0
    retries = 0
    simulated_wait_seconds = 0
    rate_limited_429 = 0
    timeouts = 0

    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    while True:
        try:
            api_calls += 1
            response = api.get(
                page=page,
                per_page=per_page,
                headers=headers
            )

        except requests.exceptions.Timeout:
            retries += 1
            timeouts += 1

            if retries >= 5:
                raise RuntimeError("Maximum retries exceeded")

            wait_seconds = 2 ** (retries - 1)

            sleep(wait_seconds)
            simulated_wait_seconds += wait_seconds
            continue


        if response.status_code == 200:
            data = response.json()
            retries = 0

            if not data:
                break

            pages_with_data += 1
            rows.extend(data)
            page += 1
        elif response.status_code in (400, 401):
            raise RuntimeError(
                f"API request failed with status code {response.status_code}"
            )
        elif response.status_code == 429:
            retries += 1
            rate_limited_429 += 1

            if retries >= 5:
                raise RuntimeError("Maximum retries exceeded")

            retry_after = response.headers.get("Retry-After")

            if retry_after is not None:
                wait_seconds = int(retry_after)
            else:
                wait_seconds = 2 ** (retries - 1)

            sleep(wait_seconds)
            simulated_wait_seconds += wait_seconds
            continue
    raw_rows_fetched = len(rows)

    seen_ids = set()
    unique_rows = []

    for ticket in rows:
        ticket_id = ticket["ticket_id"]

        if ticket_id not in seen_ids:
            seen_ids.add(ticket_id)
            unique_rows.append(ticket)

    duplicates_removed = raw_rows_fetched - len(unique_rows)
    rows = unique_rows
    auth_api = MockTicketAPI()
    auth_failure_status = None
    auth_failure_retried = False

    try:
        auth_response = auth_api.get(
            page=1,
            per_page=per_page,
            headers={}
        )

        auth_failure_status = auth_response.status_code

    except Exception:
        auth_failure_retried = True
    stats = {
        "raw_rows_fetched": raw_rows_fetched,
        "unique_tickets": len(rows),
        "duplicates_removed": duplicates_removed,
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried
    }

    return rows, stats