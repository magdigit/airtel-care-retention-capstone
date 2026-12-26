from schema_check import SCHEMA, validate_record

record = {
    "subscriber_id": "S001",
    "plan_id": "P01",
    "contract": "six-month",
    "tenure_months": "24",
    "monthly_charges_inr": "599",
    "support_calls_30d": "2",
    "autopay": "Yes"
}

errors = validate_record(record, SCHEMA)

print(errors)