
import json


# Single source of truth: used by both the prompt and the validator.
CONTRACT = {
    "reasoning": {"type": "string", "description": "One sentence explaining the classification."},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},
}


def clean_for_prompt(text):
    """Remove exclamation marks and normalize whitespace."""
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt from the shared contract."""
    contract_text = json.dumps(CONTRACT, indent=2)

    parts = [
        "You are a telecom customer-care ticket extraction assistant.",
        "Write only valid JSON following this contract.",
        "Do not include Markdown fences or explanatory text.",
        "Contract:",
        contract_text,
    ]

    if feedback:
        parts.append(feedback)

    # Keep MESSAGE as the final line.
    parts.append("MESSAGE: " + clean_for_prompt(text))

    return "\n".join(parts)


def parse(raw):
    """Parse strict JSON. Do not repair malformed model output."""
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse: response is not valid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")

    return result


def check(result):
    """Return validation problems using the shared contract."""
    problems = []

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        allowed_types = rule["type"]

        if not isinstance(allowed_types, list):
            allowed_types = [allowed_types]

        valid_type = False

        for expected in allowed_types:
            if expected == "string" and isinstance(value, str):
                valid_type = True
            elif expected == "boolean" and isinstance(value, bool):
                valid_type = True
            elif expected == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                valid_type = True
            elif expected == "null" and value is None:
                valid_type = True

        if not valid_type:
            problems.append(f"wrong type for {key}")
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"invalid value for {key}: {value}")

    return problems
