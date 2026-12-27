
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

QUEUE_SIZE = 25

URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2,
}

RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2,
}


def load_queue_data():
    """Load and join accepted extractions with ticket and churn data."""

    extractions = pd.read_csv(
        OUTPUT_DIR / "extraction_results.csv"
    )

    tickets = pd.read_csv(
        DATA_DIR / "tickets.csv"
    )

    churn_scores = pd.read_csv(
        OUTPUT_DIR / "churn_scores.csv"
    )

    subscribers = pd.read_csv(
        DATA_DIR / "subscribers.csv"
    )

    accepted = extractions[
        extractions["status"] == "accepted"
    ].copy()

    # Attach ticket metadata.
    queue = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="left",
        validate="one_to_one",
    )

    # Attach predicted churn risk.
    queue = queue.merge(
        churn_scores[
            ["subscriber_id", "churn_probability", "risk_band"]
        ],
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    # Attach actual churn outcome.
    queue = queue.merge(
        subscribers[["subscriber_id", "churned"]],
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    if queue[
        ["subscriber_id", "created_at", "risk_band", "churned"]
    ].isna().any().any():
        raise ValueError("Missing values found in required queue fields.")

    if len(accepted) != 293:
        raise AssertionError(
            f"Expected 293 accepted tickets, found {len(accepted)}."
        )

    return queue, subscribers


def build_urgency_only_queue(queue):
    """Prioritize by urgency, then creation time and ticket ID."""

    result = queue.copy()

    result["_urgency_order"] = result["urgency"].map(URGENCY_ORDER)

    if result["_urgency_order"].isna().any():
        raise ValueError("Unexpected urgency value found.")

    result = result.sort_values(
        ["_urgency_order", "created_at", "ticket_id"],
        kind="stable",
    )

    return result.head(QUEUE_SIZE).copy()


def build_risk_aware_queue(queue):
    """Prioritize by urgency, churn risk, creation time and ticket ID."""

    result = queue.copy()

    result["_urgency_order"] = result["urgency"].map(URGENCY_ORDER)
    result["_risk_order"] = result["risk_band"].map(RISK_ORDER)

    if result[["_urgency_order", "_risk_order"]].isna().any().any():
        raise ValueError("Unexpected urgency or risk-band value found.")

    result = result.sort_values(
        [
            "_urgency_order",
            "_risk_order",
            "created_at",
            "ticket_id",
        ],
        kind="stable",
    )

    return result.head(QUEUE_SIZE).copy()


def distinct_subscriber_churn_rate(queue):
    """Calculate actual churn rate using distinct subscribers."""

    distinct = queue.drop_duplicates(
        subset="subscriber_id"
    )

    return float(distinct["churned"].mean())


def main():
    queue, subscribers = load_queue_data()

    urgency_queue = build_urgency_only_queue(queue)
    risk_queue = build_risk_aware_queue(queue)

    base_churn_rate = float(subscribers["churned"].mean())

    urgency_distinct = urgency_queue["subscriber_id"].nunique()
    risk_distinct = risk_queue["subscriber_id"].nunique()

    urgency_churn_rate = distinct_subscriber_churn_rate(
        urgency_queue
    )

    risk_churn_rate = distinct_subscriber_churn_rate(
        risk_queue
    )

    risk_lift = (
        risk_churn_rate / base_churn_rate
        if base_churn_rate
        else 0.0
    )

    urgency_low_band = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    # Save the risk-aware priority queue.
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]

    risk_queue[output_columns].to_csv(
        OUTPUT_DIR / "priority_queue.csv",
        index=False,
    )

    # Save evaluation metrics.
    metrics = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": int(urgency_distinct),
        "urgency_only_churn_rate": urgency_churn_rate,
        "risk_aware_distinct_subscribers": int(risk_distinct),
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": risk_lift,
        "urgency_only_low_band_tickets": urgency_low_band,
    }

    with open(
        OUTPUT_DIR / "queue_evaluation.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    print("Accepted tickets:", len(queue))
    print("Queue size:", QUEUE_SIZE)

    print("\nUrgency-only queue:")
    print(urgency_queue[output_columns].to_string(index=False))

    print("\nRisk-aware queue:")
    print(risk_queue[output_columns].to_string(index=False))

    print("\nQueue evaluation:")
    print(json.dumps(metrics, indent=2))

    # Validate against assignment benchmarks.
    expected = {
        "base_churn_rate": 0.1386,
        "urgency_only_distinct_subscribers": 25,
        "urgency_only_churn_rate": 0.12,
        "risk_aware_distinct_subscribers": 23,
        "risk_aware_churn_rate": 0.6087,
        "risk_aware_lift": 4.39,
        "urgency_only_low_band_tickets": 17,
    }

    assert abs(
        metrics["base_churn_rate"] - expected["base_churn_rate"]
    ) < 0.001

    assert (
        metrics["urgency_only_distinct_subscribers"]
        == expected["urgency_only_distinct_subscribers"]
    )

    assert abs(
        metrics["urgency_only_churn_rate"]
        - expected["urgency_only_churn_rate"]
    ) < 0.001

    assert (
        metrics["risk_aware_distinct_subscribers"]
        == expected["risk_aware_distinct_subscribers"]
    )

    assert abs(
        metrics["risk_aware_churn_rate"]
        - expected["risk_aware_churn_rate"]
    ) < 0.001

    assert abs(
        metrics["risk_aware_lift"] - expected["risk_aware_lift"]
    ) < 0.02

    assert (
        metrics["urgency_only_low_band_tickets"]
        == expected["urgency_only_low_band_tickets"]
    )

    assert len(risk_queue) == QUEUE_SIZE

    print("\nE5 QUEUE EVALUATION PASSED")


if __name__ == "__main__":
    main()
