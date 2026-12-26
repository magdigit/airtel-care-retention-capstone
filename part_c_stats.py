from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, f_oneway

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def closed_tickets():
    tickets = pd.read_csv(ROOT / "data/clean/tickets.csv")
    tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    return tickets.loc[tickets["resolution_hours"].notna()].copy()


def save_descriptives(df):
    x = df["resolution_hours"]
    values = {
        "n": len(x),
        "mean": x.mean(),
        "median": x.median(),
        "std_sample": x.std(ddof=1),
        "std_population": x.std(ddof=0),
        "skew": x.skew(),
        "q1": x.quantile(0.25),
        "q3": x.quantile(0.75),
    }
    pd.DataFrame([{"metric": k, "value": v} for k, v in values.items()]).to_csv(
        OUT / "descriptives.csv", index=False
    )


def save_outliers(df):
    x = df["resolution_hours"]
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    rows = []
    for k in [1.0, 1.5, 3.0]:
        rows.append({"method": "IQR", "parameter": k, "count": int((x > q3 + k * iqr).sum())})
    z = (x - x.mean()) / x.std(ddof=0)
    rows.append({"method": "z-score", "parameter": 3, "count": int((z.abs() > 3).sum())})
    pd.DataFrame(rows).to_csv(OUT / "outliers.csv", index=False)


def city_tvd(sample, population):
    a = sample["city"].value_counts(normalize=True)
    b = population["city"].value_counts(normalize=True)
    cities = a.index.union(b.index)
    return 0.5 * sum(abs(a.get(c, 0) - b.get(c, 0)) for c in cities)


def save_sampling(df):
    srs = df.sample(400, random_state=7)
    stratified = df.groupby("city", group_keys=False).sample(
        frac=400 / len(df), random_state=7
    )
    convenience = df.sort_values(["city", "ticket_id"]).head(400)

    rows = []
    population_mean = df["resolution_hours"].mean()
    for name, sample in [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]:
        rows.append({
            "method": name,
            "n": len(sample),
            "mean_error": abs(sample["resolution_hours"].mean() - population_mean),
            "city_tvd": city_tvd(sample, df),
        })
    pd.DataFrame(rows).to_csv(OUT / "sampling.csv", index=False)


def save_clt(df):
    values = df["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    theoretical_se = values.std(ddof=0) / np.sqrt(50)
    empirical = means.std(ddof=1)
    result = {
        "empirical_sd_of_means": float(empirical),
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical / theoretical_se),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(df["resolution_hours"].skew()),
    }
    (OUT / "clt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def save_hypothesis_tests(df):
    x = df["resolution_hours"].to_numpy()
    rows = []

    # T1: one-sample t test, H0: population mean = 24 hours.
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(len(x)))
    df1 = len(x) - 1
    p1 = 2 * stats.t.sf(abs(t1), df1)
    rows.append(("T1", "Closed-ticket mean resolution time equals 24 hours", t1, df1, p1))

    # T2: weekday versus weekend, using the brief's pooled df simplification.
    weekday = df.loc[df["created_at"].dt.day_of_week < 5, "resolution_hours"].to_numpy()
    weekend = df.loc[df["created_at"].dt.day_of_week >= 5, "resolution_hours"].to_numpy()
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(
        weekday.var(ddof=1) / len(weekday) + weekend.var(ddof=1) / len(weekend)
    )
    df2 = len(weekday) + len(weekend) - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    rows.append(("T2", "Weekday and weekend mean resolution times are equal", t2, df2, p2))

    # T3: paired before/after measurements for all 30 agents.
    agents = pd.read_csv(ROOT / "data/agents.csv")
    differences = (
        pd.to_numeric(agents["hours_before"]) - pd.to_numeric(agents["hours_after"])
    ).to_numpy()
    t3 = differences.mean() / (differences.std(ddof=1) / np.sqrt(len(differences)))
    df3 = len(differences) - 1
    p3 = 2 * stats.t.sf(abs(t3), df3)
    rows.append(("T3", "Mean agent resolution hours before and after training are equal", t3, df3, p3))

    # T4: one-way ANOVA across the four metro cities.
    groups = [
        df.loc[df["city"] == city, "resolution_hours"].to_numpy()
        for city in METRO
    ]
    f_stat, p4 = f_oneway(*groups)
    rows.append(("T4", "Mean resolution time is equal across the four metro cities", f_stat, 3, p4))

    # T5: chi-square independence test: city by channel.
    metro = df.loc[df["city"].isin(METRO)]
    table = pd.crosstab(metro["city"], metro["channel"])
    chi_stat, p5, _, _ = chi2_contingency(table)
    rows.append(("T5", "Channel mix is independent of metro city", chi_stat, 6, p5))

    result = pd.DataFrame(
        [
            {
                "test_id": test_id,
                "description": description,
                "statistic": statistic,
                "df": degrees,
                "p_value": p_value,
                "decision": "reject_H0" if p_value < 0.05 else "fail_to_reject_H0",
            }
            for test_id, description, statistic, degrees, p_value in rows
        ]
    )
    result.to_csv(OUT / "hypothesis_tests.csv", index=False)


def save_confidence_intervals(df):
    rows = []
    for city in METRO:
        x = df.loc[df["city"] == city, "resolution_hours"].to_numpy()
        n = len(x)
        mean = x.mean()
        margin = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        rows.append({
            "city": city, "n": n, "mean": mean,
            "ci_low": mean - margin, "ci_high": mean + margin,
        })
    pd.DataFrame(rows).to_csv(OUT / "confidence_intervals.csv", index=False)


def save_error_rates(df):
    values = df["resolution_hours"].to_numpy()
    rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = values + (true_mean - values.mean())
        rng = np.random.default_rng(11)  # fresh generator for each scenario
        critical = stats.t.ppf(0.975, sample_size - 1)
        rejected = 0
        for _ in range(2000):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            statistic = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(sample_size))
            if abs(statistic) > critical:
                rejected += 1
        rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejected / 2000,
        })
    pd.DataFrame(rows).to_csv(OUT / "error_rates.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    df = closed_tickets()
    save_descriptives(df)
    save_outliers(df)
    save_sampling(df)
    save_clt(df)
    save_hypothesis_tests(df)
    save_confidence_intervals(df)
    save_error_rates(df)
    print(f"Part C complete: {len(df)} closed tickets")
    for name in [
        "descriptives.csv", "outliers.csv", "sampling.csv", "clt.json",
        "hypothesis_tests.csv", "confidence_intervals.csv", "error_rates.csv",
    ]:
        print(f"Created outputs/{name}")


if __name__ == "__main__":
    main()
