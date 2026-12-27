
import json
from pathlib import Path

import pandas as pd

from contract import clean_for_prompt, build_prompt, parse, check
from mock_llm import mock_extract


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def extract(ticket_id, text, max_attempts):
    """Extract one ticket, retrying with validation feedback."""
    feedback = ""
    total_prompt_chars = 0
    last_failure = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                + str(exc)
                + ". Return a valid JSON object only."
            )
            continue

        problems = check(result)

        if problems:
            last_failure = "validation"
            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
                + ". Correct the errors and return valid JSON only."
            )
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "result": result,
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "result": None,
        "prompt_chars": total_prompt_chars,
    }


def load_sample():
    """Load the first 300 tickets in ticket_id order."""
    path = Path("data/clean/tickets.csv")
    df = pd.read_csv(path)

    df = df.sort_values("ticket_id").head(300).copy()
    df["clean_text"] = df["text"].apply(clean_for_prompt)

    return df


def run_experiment(sample, max_attempts):
    """Run extraction for every ticket and calculate experiment metrics."""
    results = [
        extract(row.ticket_id, row.clean_text, max_attempts)
        for row in sample.itertuples(index=False)
    ]

    accepted = sum(row["status"] == "accepted" for row in results)
    rejected = len(results) - accepted
    total_calls = sum(row["attempts"] for row in results)
    total_prompt_chars = sum(row["prompt_chars"] for row in results)

    summary = {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_calls / len(results),
        "prompt_chars": total_prompt_chars,
    }

    return results, summary


def main():
    sample = load_sample()

    # Prompt cleaning measurements.
    chars_before = int(sample["text"].astype(str).str.len().sum())
    chars_after = int(sample["clean_text"].str.len().sum())
    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before else 0
    )

    cleaning = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2),
    }

    with open(OUTPUT_DIR / "prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning, f, indent=2)

    tradeoff_rows = []
    two_attempt_results = []

    for max_attempts in (1, 2, 3):
        results, summary = run_experiment(sample, max_attempts)
        tradeoff_rows.append(summary)

        if max_attempts == 2:
            two_attempt_results = results

    pd.DataFrame(tradeoff_rows).to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv", index=False
    )

    # Save only the required result columns.
    result_rows = [
        {
            "ticket_id": row["ticket_id"],
            "status": row["status"],
            "attempts": row["attempts"],
            "failure_reason": row["failure_reason"],
            "issue_type": row["issue_type"],
            "urgency": row["urgency"],
        }
        for row in two_attempt_results
    ]

    pd.DataFrame(result_rows).to_csv(
        OUTPUT_DIR / "extraction_results.csv", index=False
    )

    # Compare accepted issue types with the source ticket category.
    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }

    accepted_rows = [
        row for row in two_attempt_results
        if row["status"] == "accepted"
    ]

    category_lookup = sample.set_index("ticket_id")["category"].to_dict()

    agreements = 0

    for row in accepted_rows:
        expected = category_map.get(category_lookup[row["ticket_id"]], "other")
        if row["issue_type"] == expected:
            agreements += 1

    quality = {
        "accepted": len(accepted_rows),
        "issue_type_agreement": (
            agreements / len(accepted_rows) if accepted_rows else 0
        ),
    }

    with open(OUTPUT_DIR / "extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    print("\nE1 EXTRACTION COMPLETE")
    print("\nTrade-off:")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("\nPrompt cleaning:")
    print(json.dumps(cleaning, indent=2))
    print("\nExtraction quality:")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
