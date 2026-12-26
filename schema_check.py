
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    },
}

def safe_int(value):
    try:
        int(value)
        return True
    except (ValueError, TypeError):
        return False

def safe_float(value):
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False

def validate_record(record, schema):
    errors = []

    for field, rules in schema.items():

        value = record.get(field, "")

        if value is None or str(value).strip() in ["", "NA", "null", "None"]:
            if rules.get("required", False):
                errors.append((field, "required"))

            continue
        expected_type = rules.get("type")

        if expected_type == "int":
            if not safe_int(value):
                errors.append((field, "type"))
                continue

        elif expected_type == "float":
            if not safe_float(value):
                errors.append((field, "type"))
                continue
        
        if expected_type in ["int", "float"]:
            numeric_value = (
                int(value) if expected_type == "int"
                else float(value)
            )

            if "min" in rules and numeric_value < rules["min"]:
                errors.append((field, "min"))

            if "max" in rules and numeric_value > rules["max"]:
                errors.append((field, "max"))

        if "allowed" in rules:
            if value not in rules["allowed"]:
                errors.append((field, "allowed"))

    return errors