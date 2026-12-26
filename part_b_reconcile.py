
"""
Part B engine reconciliation.

SQL ROUND uses half-away-from-zero rounding, while pandas rounds ties to
the even digit. Therefore q08 subscriber S1861 can differ by 0.01:
SQLite -15.63 versus pandas -15.62 (absolute difference
0.010000000000001563). The comparison allows 0.01 + 1e-9.
"""

import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "care.db"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def read_sql_output(name):
    return pd.read_csv(OUT / f"sql_{name}.csv")


def read_table(connection, table):
    return pd.read_sql_query(f"SELECT * FROM {table}", connection)


def load_named_queries():
    text = (ROOT / "queries.sql").read_text(encoding="utf-8")
    queries = {}
    current_name = None
    current_lines = []

    for line in text.splitlines():
        if line.startswith("-- name:"):
            if current_name:
                queries[current_name] = "\n".join(current_lines).strip()
            current_name = line.split(":", 1)[1].strip()
            current_lines = []
        elif current_name:
            current_lines.append(line)

    if current_name:
        queries[current_name] = "\n".join(current_lines).strip()

    return queries


def pandas_q02(subscribers, plans):
    joined = subscribers.merge(
        plans[["plan_id"]],
        on="plan_id",
        how="inner"
    )
    result = (
        joined.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda x: x.mean() * 100)
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    return result


def pandas_q03(subscribers, plans):
    counts = (
        subscribers.groupby("plan_id", as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
    )
    result = plans[["plan_id", "plan_name"]].merge(
        counts, on="plan_id", how="left"
    )
    result["subscribers"] = result["subscribers"].fillna(0).astype(int)
    return result.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(
        tickets.loc[tickets["category"] == "billing", "subscriber_id"]
        .dropna().unique()
    )
    router = set(
        tickets.loc[tickets["category"] == "router", "subscriber_id"]
        .dropna().unique()
    )

    result = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])
    return result


def pandas_q07(subscribers):
    result = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    result = result.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    grouped = result.groupby("city")["monthly_charges_inr"]

    result["row_num"] = grouped.rank(method="first", ascending=False).astype(int)
    result["rnk"] = grouped.rank(method="min", ascending=False).astype(int)
    result["dense_rnk"] = grouped.rank(method="dense", ascending=False).astype(int)
    result["city_avg_charges_inr"] = (
        result.groupby("city")["monthly_charges_inr"].transform("mean")
    )

    result = result[result["row_num"] <= 3]
    return result[
        [
            "city", "subscriber_id", "monthly_charges_inr",
            "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
        ]
    ].reset_index(drop=True)



def pandas_q08(usage):
    usage = usage.copy()
    usage["month"] = usage["month"].astype(str)
    usage = usage.sort_values(["subscriber_id", "month"])

    # Previous month's usage for each subscriber.
    usage["previous_month_gb"] = (
        usage.groupby("subscriber_id")["data_gb"].shift(1)
    )

    # Three-month rolling average ending in the current month.
    usage["rolling_avg"] = (
        usage.groupby("subscriber_id")["data_gb"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )

    # Keep October rows.
    october = usage[usage["month"].str.endswith("-10")].copy()

    result = october.rename(columns={
        "data_gb": "usage_oct_gb",
        "previous_month_gb": "usage_sep_gb",
        "rolling_avg": "usage_3m_avg_gb"
    })

    result["usage_change_pct"] = (
        100 * (result["usage_oct_gb"] - result["usage_sep_gb"])
        / result["usage_sep_gb"]
    ).round(2)

    result["usage_3m_avg_gb"] = result["usage_3m_avg_gb"].round(2)

    return result[
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    ].sort_values("subscriber_id").reset_index(drop=True)



def duckdb_q07(subscribers):
    query = """
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg_charges_inr
        FROM subscribers_df
        QUALIFY row_num <= 3
        ORDER BY city, row_num
    """
    return duckdb.sql(query).df()


def duckdb_q08(usage):
    query = """
        WITH usage_windows AS (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id ORDER BY month
                ) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_gb
            FROM usage_df
        )
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            usage_sep_gb,
            ROUND(
                100.0 * (data_gb - usage_sep_gb) / usage_sep_gb, 2
            ) AS usage_change_pct,
            ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
        FROM usage_windows
        WHERE substr(month, 6, 2) = '10'
        ORDER BY subscriber_id
    """
    return duckdb.sql(query).df()


def frames_match(left, right, columns):
    if len(left) != len(right):
        return False

    left = left[columns].reset_index(drop=True)
    right = right[columns].reset_index(drop=True)

    for column in columns:
        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(right[column]):
            a = pd.to_numeric(left[column], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(right[column], errors="coerce").to_numpy(dtype=float)

            if not np.all(
                np.isclose(a, b, atol=0.01 + 1e-9, rtol=0, equal_nan=True)
            ):
                return False
        else:
            a = left[column].fillna("").astype(str)
            b = right[column].fillna("").astype(str)
            if not a.equals(b):
                return False

    return True


def main():
    connection = sqlite3.connect(DB)
    connection.execute("PRAGMA foreign_keys = ON")

    subscribers = read_table(connection, "subscribers")
    plans = read_table(connection, "plans")
    tickets = read_table(connection, "tickets")
    usage = read_table(connection, "monthly_usage")

    # Load the SQL results generated by run_queries.py.
    sql_results = {
        "q02": read_sql_output("q02_plan_summary"),
        "q03": read_sql_output("q03_plan_leftjoin"),
        "q05": read_sql_output("q05_set_operations"),
        "q07": read_sql_output("q07_top_per_city"),
        "q08": read_sql_output("q08_usage_trend"),
    }

    pandas_results = {
        "q02": pandas_q02(subscribers, plans),
        "q03": pandas_q03(subscribers, plans),
        "q05": pandas_q05(tickets),
        "q07": pandas_q07(subscribers),
        "q08": pandas_q08(usage),
    }

    columns = {
        "q02": ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"],
        "q03": ["plan_id", "plan_name", "subscribers"],
        "q05": ["n_union_all", "n_union", "n_intersect", "n_billing_only"],
        "q07": [
            "city", "subscriber_id", "monthly_charges_inr",
            "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
        ],
        "q08": [
            "subscriber_id", "usage_oct_gb", "usage_sep_gb",
            "usage_change_pct", "usage_3m_avg_gb"
        ],
    }

    reconciliation = []

    for name in ["q02", "q03", "q05", "q07", "q08"]:
        sql_df = sql_results[name]
        other_df = pandas_results[name]
        reconciliation.append({
            "query": name,
            "engine": "pandas",
            "rows_sql": len(sql_df),
            "rows_other": len(other_df),
            "match": frames_match(sql_df, other_df, columns[name]),
        })

    # DuckDB q07, operating directly on the pandas DataFrame.
    duckdb.register("subscribers_df", subscribers)
    duck_q07 = duckdb_q07(subscribers)
    reconciliation.append({
        "query": "q07",
        "engine": "duckdb",
        "rows_sql": len(sql_results["q07"]),
        "rows_other": len(duck_q07),
        "match": frames_match(
            sql_results["q07"], duck_q07, columns["q07"]
        ),
    })

    pd.DataFrame(reconciliation).to_csv(
        OUT / "sql_pandas_reconciliation.csv", index=False
    )

    # q01 filter without LIMIT/OFFSET.
    q01_count = connection.execute("""
        SELECT COUNT(*)
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
    """).fetchone()[0]

    (OUT / "q01_unpaged_rows.txt").write_text(
        f"{q01_count}\n", encoding="utf-8"
    )

    # Time q07 and q08 in SQLite, pandas and DuckDB.
    named_queries = load_named_queries()
    timings = []

    for query_name, sql_name in [
        ("q07", "q07_top_per_city"),
        ("q08", "q08_usage_trend"),
    ]:
        sql = named_queries[sql_name]
        start = time.perf_counter()
        connection.execute(sql).fetchall()
        timings.append({
            "engine": "SQLite",
            "query": query_name,
            "seconds": time.perf_counter() - start,
        })

    for query_name, function, argument in [
        ("q07", pandas_q07, subscribers),
        ("q08", pandas_q08, usage),
    ]:
        start = time.perf_counter()
        function(argument)
        timings.append({
            "engine": "pandas",
            "query": query_name,
            "seconds": time.perf_counter() - start,
        })

    duckdb.register("usage_df", usage)

    for query_name, function, argument in [
        ("q07", duckdb_q07, subscribers),
        ("q08", duckdb_q08, usage),
    ]:
        start = time.perf_counter()
        function(argument)
        timings.append({
            "engine": "DuckDB",
            "query": query_name,
            "seconds": time.perf_counter() - start,
        })

    pd.DataFrame(timings).to_csv(
        OUT / "engine_comparison.csv", index=False
    )

    connection.close()

    print("Reconciliation:")
    print(pd.DataFrame(reconciliation).to_string(index=False))
    print(f"\nq01 unpaged rows: {q01_count}")
    print("\nEngine timings:")
    print(pd.DataFrame(timings).to_string(index=False))


if __name__ == "__main__":
    main()
