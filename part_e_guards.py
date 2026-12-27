import json
from pathlib import Path

from matplotlib import text
import pandas as pd

from guards import RateLimiter, guard


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def run_guard_tests():
    tests = pd.read_csv(DATA_DIR / "guard_tests.csv")

    results = []

    for _, row in tests.iterrows():
        text = "" if pd.isna(row["text"]) else str(row["text"])
        got = guard(text)
        expected = row["expected"]

        results.append({
            "test_id": row["test_id"],
            "expected": expected,
            "got": got,
            "pass": got == expected,
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_DIR / "guard_results.csv", index=False)

    print("Guard test results:")
    print(result_df.to_string(index=False))
    print(
        f"\nGuard tests passed: "
        f"{result_df['pass'].sum()}/{len(result_df)}"
    )

    if not result_df["pass"].all():
        raise AssertionError("One or more guard tests failed.")


def run_rate_limit_tests():
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(max_calls=10, window_seconds=60)

    results = []

    for index, timestamp in enumerate(timestamps):
        allowed = limiter.allow(timestamp)

        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed,
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        OUTPUT_DIR / "rate_limit_results.csv",
        index=False
    )

    print("\nRate limiter results:")
    print(result_df.to_string(index=False))

    expected = [
        True, True, True, True, True, True, True, True,
        True, True, False, False, False, True, True, True
    ]

    if result_df["allowed"].tolist() != expected:
        raise AssertionError("Rate limiter results do not match expected values.")

    print("\nRate limiter tests passed: 16/16")


if __name__ == "__main__":
    run_guard_tests()
    run_rate_limit_tests()

    print("\nE3 GUARD RAILS COMPLETE")