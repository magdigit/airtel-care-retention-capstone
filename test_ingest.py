
from part_a_ingest import fetch_all
from mock_api import MockTicketAPI


# Test 1: Main ticket ingestion
api = MockTicketAPI()

rows, stats = fetch_all(
    api,
    per_page=50,
    sleep=lambda s: None
)

print("Total unique tickets:", len(rows))

print("\nIngestion statistics:")
print(stats)


# Test 2: Authentication failure
print("\nTesting authentication failure:")

auth_api = MockTicketAPI()

response = auth_api.get(
    page=1,
    per_page=50,
    headers={}
)

print("Status code:", response.status_code)
print("Response data:", response.json())
