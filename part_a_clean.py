
import os
import json
import pandas as pd

from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
from schema_check import SCHEMA, validate_record

def validate_dataframe(df, stage):
    validation_counts = {}
    rows_with_violations = 0

    for _, row in df.iterrows():

        record = row.to_dict()

        errors = validate_record(record, SCHEMA)

        if errors:
            rows_with_violations += 1

        for field, rule in errors:
            key = (field, rule)

            validation_counts[key] = validation_counts.get(key, 0) + 1

    report_rows = []

    for (field, rule), count in validation_counts.items():
        report_rows.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })

    return report_rows


# Helper function to identify missing values
def is_missing(series):
    return (
        series.str.strip()
        .isin(["", "NA", "null", "None"])
    )

def normalize_text(series):
    return (
        series
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


os.makedirs("outputs", exist_ok=True)

api = MockTicketAPI()

tickets, ingest_stats = fetch_all(
    api,
    per_page=50,
    sleep=lambda s: None
)

with open("outputs/ingest_report.json", "w") as file:
    json.dump(ingest_stats, file, indent=4)

print("Ticket ingestion report saved successfully.")

# Read raw subscriber data
subscribers = pd.read_csv(
    "data/raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)

# Read plan data
plans = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)

# First four audit checks
audit_checks = []

audit_checks.append(("rows", len(subscribers)))

audit_checks.append((
    "exact_duplicate_rows",
    subscribers.duplicated().sum()
))

subscribers_without_exact_duplicates = subscribers.drop_duplicates()

audit_checks.append((
    "key_duplicate_rows_after_exact",
    subscribers_without_exact_duplicates.duplicated(
        subset=["subscriber_id"]
    ).sum()
))

audit_checks.append((
    "missing_tenure_months",
    is_missing(subscribers["tenure_months"]).sum()
))


# Display the results
print("\nFirst four audit checks:")

for check, value in audit_checks:
    print(check, ":", value)

# Missing value checks
audit_checks.append((
    "missing_monthly_charges_inr",
    is_missing(subscribers["monthly_charges_inr"]).sum()
))

audit_checks.append((
    "missing_support_calls_30d",
    is_missing(subscribers["support_calls_30d"]).sum()
))

audit_checks.append((
    "missing_plan_id",
    is_missing(subscribers["plan_id"]).sum()
))


# Distinct raw value checks
audit_checks.append((
    "contract_distinct_raw",
    subscribers["contract"].nunique()
))

audit_checks.append((
    "city_distinct_raw",
    subscribers["city"].nunique()
))


# Tenure outside the allowed range
tenure = pd.to_numeric(
    subscribers["tenure_months"],
    errors="coerce"
)

audit_checks.append((
    "tenure_out_of_range",
    ((tenure < 1) | (tenure > 72)).sum()
))


# Convert monthly charges into numeric values
charges = pd.to_numeric(
    subscribers["monthly_charges_inr"],
    errors="coerce"
)

# Check for zero or negative monthly charges
audit_checks.append((
    "monthly_charges_not_positive",
    (charges <= 0).sum()
))


# Convert total billed into numeric values
total_billed = pd.to_numeric(
    subscribers["total_billed_inr"],
    errors="coerce"
)

# Identify records with valid tenure and positive charges
valid_billing = (
    (tenure >= 1) &
    (tenure <= 72) &
    (charges > 0)
)

# Compare total billed against expected billing
expected_billing = tenure * charges

billing_mismatch = (
    valid_billing &
    (total_billed != expected_billing)
)

audit_checks.append((
    "billing_total_mismatch",
    billing_mismatch.sum()
))


# Check signup dates that cannot be parsed
signup_dates = pd.to_datetime(
    subscribers["signup_date"],
    errors="coerce"
)

audit_checks.append((
    "unparseable_signup_date",
    signup_dates.isna().sum()
))


# Identify unknown plan IDs
known_plan_ids = set(plans["plan_id"])

unknown_plans = (
    ~is_missing(subscribers["plan_id"]) &
    ~subscribers["plan_id"].isin(known_plan_ids)
)

audit_checks.append((
    "unknown_plan_id",
    unknown_plans.sum()
))


# Display all 14 audit checks
print("\nComplete subscriber audit:")

for check, value in audit_checks:
    print(check, ":", value)


# Display all nine checks
print("\nFirst nine audit checks:")

for check, value in audit_checks:
    print(check, ":", value)


# Create audit report DataFrame
audit_report = pd.DataFrame(
    audit_checks,
    columns=["check", "value"]
)

# Save audit report
audit_report.to_csv(
    "outputs/audit_report.csv",
    index=False
)

print("\nAudit report saved successfully.")

# Validate raw subscriber data
raw_validation_rows = validate_dataframe(
    subscribers,
    "raw"
)

print("\nRaw validation completed.")
print(raw_validation_rows)

# Normalize whitespace in all subscriber columns
for column in subscribers.columns:
    subscribers[column] = normalize_text(
        subscribers[column]
    )

# Standardize missing values in subscriber data
for column in subscribers.columns:
    if column != "cancellation_reason":
        subscribers[column] = subscribers[column].replace(
            ["", "NA", "null", "None"],
            pd.NA
        )

# Standardize name and city
subscribers["name"] = subscribers["name"].str.title()
subscribers["city"] = subscribers["city"].str.title()

# Standardize phone numbers
subscribers["phone"] = (
    subscribers["phone"]
    .str.replace(r"\D", "", regex=True)
    .str[-10:]
)

# Standardize contract values
subscribers["contract"] = (
    subscribers["contract"]
    .str.lower()
    .str.replace(" ", "-", regex=False)
    .str.replace(
        "mnth-to-month",
        "month-to-month",
        regex=False
    )
)

# Step 1: Remove exact duplicate rows

exact_duplicates_dropped = subscribers.duplicated().sum()
subscribers = subscribers.drop_duplicates().copy()

print("\nAfter removing exact duplicates:")
print("Remaining rows:", len(subscribers))


# Step 2: Track original row order
subscribers["_original_order"] = range(len(subscribers))

stale_key_duplicates_dropped = subscribers.duplicated(
    subset=["subscriber_id"]
).sum()

# Sort by subscriber ID, update timestamp and original order
subscribers = subscribers.sort_values(
    by=["subscriber_id", "last_updated", "_original_order"]
)

# Keep the latest record for each subscriber
subscribers = subscribers.drop_duplicates(
    subset=["subscriber_id"],
    keep="last"
).copy()

# Remove temporary column
subscribers = subscribers.drop(
    columns=["_original_order"]
)

print("\nAfter removing duplicate subscriber IDs:")
print("Remaining rows:", len(subscribers))

# Identify valid plan IDs
valid_plan_ids = set(plans["plan_id"])

# Identify subscribers with missing or unknown plan IDs
invalid_plan_mask = (
    subscribers["plan_id"].isna()
    | (~subscribers["plan_id"].isin(valid_plan_ids))
)

# Separate rejected and valid subscribers
rejected_subscribers = subscribers[invalid_plan_mask].copy()

subscribers = subscribers[~invalid_plan_mask].copy()

# Preserve original charges for the imputation experiment
experiment_source = subscribers[
    ["subscriber_id", "plan_id", "monthly_charges_inr"]
].copy()

# Record rejected subscribers and their reasons
rejected_subscriber_rows = []

for _, row in rejected_subscribers.iterrows():
    reason = (
        "missing_plan_id"
        if pd.isna(row["plan_id"])
        else "unknown_plan_id"
    )

    rejected_subscriber_rows.append({
        "entity": "subscriber",
        "record_id": row["subscriber_id"],
        "reason": reason
    })


# Step 3: Convert numeric columns

numeric_columns = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d"
]

for column in numeric_columns:
    subscribers[column] = pd.to_numeric(
        subscribers[column],
        errors="coerce"
    )


# Step 4: Identify values that need imputation

# Initially, mark existing missing values
subscribers["tenure_months_imputed"] = (
    subscribers["tenure_months"].isna()
)

subscribers["monthly_charges_inr_imputed"] = (
    subscribers["monthly_charges_inr"].isna()
)

subscribers["support_calls_30d_imputed"] = (
    subscribers["support_calls_30d"].isna()
)

# Mark invalid tenure values
invalid_tenure = (
    (subscribers["tenure_months"] < 1)
    | (subscribers["tenure_months"] > 72)
)

subscribers.loc[invalid_tenure, "tenure_months"] = pd.NA
subscribers.loc[invalid_tenure, "tenure_months_imputed"] = True

# Mark invalid monthly charges
invalid_charges = subscribers["monthly_charges_inr"] <= 0

subscribers.loc[invalid_charges, "monthly_charges_inr"] = pd.NA
subscribers.loc[invalid_charges, "monthly_charges_inr_imputed"] = True


# Step 5: Impute missing values

# Calculate global medians
tenure_median = subscribers["tenure_months"].median()

support_calls_median = subscribers["support_calls_30d"].median()

# Calculate median monthly charges separately for each plan
plan_medians = (
    subscribers.groupby("plan_id")["monthly_charges_inr"]
    .transform("median")
)

# Fill missing values
subscribers["tenure_months"] = (
    subscribers["tenure_months"].fillna(tenure_median)
)

subscribers["support_calls_30d"] = (
    subscribers["support_calls_30d"].fillna(support_calls_median)
)

subscribers["monthly_charges_inr"] = (
    subscribers["monthly_charges_inr"].fillna(plan_medians)
)


# Step 6: Create billing mismatch flag

total_billed_numeric = pd.to_numeric(
    subscribers["total_billed_inr"],
    errors="coerce"
)

expected_billing = (
    subscribers["tenure_months"]
    * subscribers["monthly_charges_inr"]
)

billing_check_allowed = (
    ~subscribers["tenure_months_imputed"]
    & ~subscribers["monthly_charges_inr_imputed"]
    & total_billed_numeric.notna()
)

subscribers["billing_mismatch"] = (
    billing_check_allowed
    & total_billed_numeric.ne(expected_billing)
)

# Step 7: Parse signup dates

parsed_dates = pd.to_datetime(
    subscribers["signup_date"],
    errors="coerce"
)

subscribers["signup_date_invalid"] = parsed_dates.isna()

subscribers["signup_date"] = (
    parsed_dates.dt.strftime("%Y-%m-%d").fillna("")
)

# Step 8: Convert numeric columns to integers

integer_columns = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d"
]

for column in integer_columns:
    subscribers[column] = subscribers[column].astype("int64")

# Step 9: Select the exact final output columns

final_columns = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid"
]

subscribers = (
    subscribers[final_columns]
    .sort_values("subscriber_id")
    .reset_index(drop=True)
)

# Save final cleaned subscribers
subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("\nFinal subscriber dataset:")
print("Rows:", len(subscribers))
print("Columns:", len(subscribers.columns))
print("Billing mismatches:", subscribers["billing_mismatch"].sum())
print("Invalid signup dates:", subscribers["signup_date_invalid"].sum())
print("Saved: data/clean/subscribers.csv")


# Display imputation results
print("\nImputation results:")
print("Global tenure median:", tenure_median)
print("Global support calls median:", support_calls_median)

print("\nMonthly charges median by plan:")
print(
    subscribers.groupby("plan_id")["monthly_charges_inr"]
    .median()
)

# Check remaining missing values
print("\nMissing values after imputation:")

for column in numeric_columns:
    print(column, ":", subscribers[column].isna().sum())


print("\nNumeric cleaning results:")

print(
    "Tenure values needing imputation:",
    subscribers["tenure_months_imputed"].sum()
)

print(
    "Monthly charges needing imputation:",
    subscribers["monthly_charges_inr_imputed"].sum()
)

print(
    "Support calls needing imputation:",
    subscribers["support_calls_30d_imputed"].sum()
)

print("\nPlan validation results:")
print("Rejected subscribers:", len(rejected_subscribers))
print("Remaining valid subscribers:", len(subscribers))


# Display standardized contract values
print("\nStandardized contract values:")
print(subscribers["contract"].value_counts(dropna=False))


# Display cleaned subscriber data
print("\nSubscriber data after duplicate removal:")
print("Total rows:", len(subscribers))
print("Total columns:", len(subscribers.columns))

print("\nFirst 5 records:")
print(subscribers.head())

# ============================================================
# PART A: CLEAN TICKETS AND MONTHLY USAGE
# ============================================================

import hashlib
import random
import subprocess
import sys

os.makedirs("data/clean", exist_ok=True)

# ------------------------------------------------------------
# 1. Clean tickets
# ------------------------------------------------------------

tickets_df = pd.DataFrame(tickets)

clean_subscriber_ids = set(subscribers["subscriber_id"])

orphan_ticket_mask = ~tickets_df["subscriber_id"].isin(
    clean_subscriber_ids
)

rejected_tickets_df = tickets_df[orphan_ticket_mask].copy()
clean_tickets = tickets_df[~orphan_ticket_mask].copy()

# Record rejected tickets
rejected_ticket_rows = []

for _, row in rejected_tickets_df.iterrows():
    rejected_ticket_rows.append({
        "entity": "ticket",
        "record_id": row["ticket_id"],
        "reason": "orphan_subscriber"
    })

# Parse ticket timestamps
parsed_created_at = pd.to_datetime(
    clean_tickets["created_at"],
    errors="coerce"
)

clean_tickets["created_at"] = (
    parsed_created_at.dt.strftime("%Y-%m-%dT%H:%M:%S")
)

# Keep resolution_hours empty for open tickets
clean_tickets["resolution_hours"] = pd.to_numeric(
    clean_tickets["resolution_hours"],
    errors="coerce"
)

ticket_columns = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text"
]

clean_tickets = (
    clean_tickets[ticket_columns]
    .sort_values("ticket_id")
    .reset_index(drop=True)
)

clean_tickets.to_csv(
    "data/clean/tickets.csv",
    index=False
)

print("\nTicket cleaning:")
print("Tickets rejected:", len(rejected_tickets_df))
print("Clean tickets:", len(clean_tickets))
print(
    "Open tickets:",
    clean_tickets["resolution_hours"].isna().sum()
)


# ------------------------------------------------------------
# 2. Clean monthly usage
# ------------------------------------------------------------

usage = pd.read_csv(
    "data/monthly_usage.csv",
    dtype=str,
    keep_default_na=False
)

for column in usage.columns:
    usage[column] = normalize_text(usage[column])

usage["subscriber_id"] = usage["subscriber_id"].str.strip()
usage["month"] = usage["month"].str.strip()

orphan_usage_mask = ~usage["subscriber_id"].isin(
    clean_subscriber_ids
)

rejected_usage = usage[orphan_usage_mask].copy()
clean_usage = usage[~orphan_usage_mask].copy()

# Record rejected usage rows
rejected_usage_rows = []

for _, row in rejected_usage.iterrows():
    rejected_usage_rows.append({
        "entity": "monthly_usage",
        "record_id": (
            str(row["subscriber_id"]) + "|" + str(row["month"])
        ),
        "reason": "orphan_subscriber"
    })

clean_usage["data_gb"] = pd.to_numeric(
    clean_usage["data_gb"],
    errors="coerce"
)

clean_usage = (
    clean_usage
    .sort_values(["subscriber_id", "month"])
    .reset_index(drop=True)
)

clean_usage.to_csv(
    "data/clean/monthly_usage.csv",
    index=False
)

print("\nMonthly usage cleaning:")
print("Rejected usage rows:", len(rejected_usage))
print("Clean usage rows:", len(clean_usage))


# ------------------------------------------------------------
# 3. Combine all rejected records
# ------------------------------------------------------------

all_rejected_rows = (
    rejected_subscriber_rows
    + rejected_ticket_rows
    + rejected_usage_rows
)

rejected_report = pd.DataFrame(
    all_rejected_rows,
    columns=["entity", "record_id", "reason"]
)

rejected_report.to_csv(
    "outputs/rejected_rows.csv",
    index=False
)

print("\nRejected records:")
print(rejected_report["entity"].value_counts())
print("Total rejected:", len(rejected_report))


# ------------------------------------------------------------
# 4. Validate the cleaned subscriber data
# ------------------------------------------------------------

clean_validation_input = subscribers[
    list(SCHEMA.keys())
].astype(str)

clean_validation_rows = validate_dataframe(
    clean_validation_input,
    "clean"
)

validation_report = pd.DataFrame(
    raw_validation_rows + clean_validation_rows,
    columns=["stage", "field", "rule", "violations"]
)

validation_report.to_csv(
    "outputs/validation_report.csv",
    index=False
)

print("\nValidation report:")
print(validation_report.to_string(index=False))


# ------------------------------------------------------------
# 5. Run the monthly-charge imputation experiment
# ------------------------------------------------------------

experiment_source["monthly_charges_inr"] = pd.to_numeric(
    experiment_source["monthly_charges_inr"],
    errors="coerce"
)

# Keep only charges that were present and valid in the raw data
experiment_source = experiment_source[
    experiment_source["monthly_charges_inr"].notna()
    & (experiment_source["monthly_charges_inr"] > 0)
].copy()

experiment_source = experiment_source.sort_values(
    "subscriber_id"
).reset_index(drop=True)

# Select 200 rows using the required random seed
rng = random.Random(7)

selected_indices = rng.sample(
    range(len(experiment_source)),
    200
)

hidden = experiment_source.iloc[selected_indices].copy()
training = experiment_source.drop(selected_indices).copy()

# Strategy 1: global mean
global_mean = training["monthly_charges_inr"].mean()

mean_predictions = [global_mean] * len(hidden)

# Strategy 2: global median
global_median = training["monthly_charges_inr"].median()

median_predictions = [global_median] * len(hidden)

# Strategy 3: median within plan
plan_medians_experiment = (
    training.groupby("plan_id")["monthly_charges_inr"].median()
)

plan_predictions = hidden["plan_id"].map(
    plan_medians_experiment
)

# Calculate mean absolute error
actual_values = hidden["monthly_charges_inr"].tolist()

global_mean_mae = sum(
    abs(actual - predicted)
    for actual, predicted in zip(actual_values, mean_predictions)
) / len(actual_values)

global_median_mae = sum(
    abs(actual - predicted)
    for actual, predicted in zip(actual_values, median_predictions)
) / len(actual_values)

plan_median_mae = sum(
    abs(actual - predicted)
    for actual, predicted in zip(actual_values, plan_predictions)
) / len(actual_values)

imputation_experiment = pd.DataFrame([
    {
        "strategy": "global_mean",
        "mae_inr": round(global_mean_mae, 2)
    },
    {
        "strategy": "global_median",
        "mae_inr": round(global_median_mae, 2)
    },
    {
        "strategy": "plan_median",
        "mae_inr": round(plan_median_mae, 2)
    }
])

imputation_experiment.to_csv(
    "outputs/imputation_experiment.csv",
    index=False
)

print("\nImputation experiment:")
print(imputation_experiment.to_string(index=False))


# ------------------------------------------------------------
# 6. Check final subscriber data types and quality
# ------------------------------------------------------------

# The assignment requires these columns to be integers.
for column in [
    "tenure_months",
    "support_calls_30d",
    "retention_offer_declined",
    "churned"
]:
    subscribers[column] = subscribers[column].astype(int)

# Rewrite the subscriber file after the integer conversions.
subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("\nFinal quality checks:")
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Unique phone numbers:", subscribers["phone"].nunique())
print("Distinct cities:", subscribers["city"].nunique())
print("Churned subscribers:", subscribers["churned"].sum())
print(
    "Autopay Yes:",
    (subscribers["autopay"] == "Yes").sum()
)


# ------------------------------------------------------------
# 7. Generate SHA-256 hashes from two full cleaning runs
# ------------------------------------------------------------

def get_subscriber_file_hash():
    sha256 = hashlib.sha256()

    with open("data/clean/subscribers.csv", "rb") as file:
        sha256.update(file.read())

    return sha256.hexdigest()


sha256_run1 = get_subscriber_file_hash()

# Run the complete cleaning script a second time.
# The environment variable prevents an endless repeat.
if os.environ.get("CAPSTONE_HASH_RECHECK") == "1":
    sha256_run2 = get_subscriber_file_hash()

else:
    recheck_environment = os.environ.copy()
    recheck_environment["CAPSTONE_HASH_RECHECK"] = "1"

    subprocess.run(
        [sys.executable, os.path.abspath(__file__)],
        check=True,
        env=recheck_environment,
        stdout=subprocess.DEVNULL
    )

    sha256_run2 = get_subscriber_file_hash()


# ------------------------------------------------------------
# 8. Write the final cleaning log
# ------------------------------------------------------------

clean_log = {
    "exact_duplicates_dropped": int(exact_duplicates_dropped),
    "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
    "rejected_subscribers": int(len(rejected_subscribers)),
    "imputed_tenure_months": int(subscribers["tenure_months_imputed"].sum()),
    "imputed_monthly_charges_inr": int(subscribers["monthly_charges_inr_imputed"].sum()),
    "imputed_support_calls_30d": int(subscribers["support_calls_30d_imputed"].sum()),
    "billing_mismatch_flagged": int(subscribers["billing_mismatch"].sum()),
    "signup_date_invalid_flagged": int(subscribers["signup_date_invalid"].sum()),
    "subscribers_out": int(len(subscribers)),
    "tickets_out": int(len(clean_tickets)),
    "usage_rows_out": int(len(clean_usage)),
    "rejected_tickets": int(len(rejected_tickets_df)),
    "rejected_usage_rows": int(len(rejected_usage)),
    "sha256_run1": sha256_run1,
    "sha256_run2": sha256_run2
}

with open("outputs/clean_log.json", "w") as file:
    json.dump(clean_log, file, indent=4)

print("\nFinal cleaning log:")
print(json.dumps(clean_log, indent=4))

print("\nPART A CLEANING COMPLETED.")