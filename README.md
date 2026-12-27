# Airtel Care and Retention Desk
## Churn Model and Grounded Care Assistant

**Capstone Project — Data Science and Artificial Intelligence Program**
**Masai by E&ICT, IIT Roorkee**

## Project overview

This project builds an offline customer-care and retention workflow using synthetic Airtel-style subscriber, ticket, usage, and knowledge-base data.

The solution covers five stages:

1. **Data ingestion and cleaning:** Fetch, validate, deduplicate, and prepare subscriber and ticket data.
2. **Relational database and SQL:** Build a constrained SQLite database, answer analytical questions, and reconcile SQL results with pandas and DuckDB.
3. **Statistical analysis:** Examine ticket resolution times, sampling, confidence intervals, hypothesis tests, and outliers.
4. **Churn prediction:** Compare classification models, detect leakage, handle class imbalance, and choose an outreach threshold using business economics.
5. **Care assistant:** Extract structured ticket information, retrieve grounded knowledge-base answers, apply guard rails, provide a Streamlit interface, and prioritize tickets using churn risk.

All experiments run locally using the provided mock API and mock LLM. The data is synthetic; no real customer information or live Airtel systems are used.

---

# Part A — Data Ingestion and Cleaning

### A-1. Which three audit findings would distort a churn model the most if left untreated?

Three important findings are the 30 exact duplicate rows, 20 additional stale-key duplicates, and 90 billing-total mismatches. Duplicate records can give some subscribers or behaviours disproportionate weight during training. Billing mismatches can make the relationship between tenure and monthly charges unreliable if they are silently treated as correct values. There are also 13 distinct raw contract values, indicating substantial category inconsistency; using these uncleaned values would create misleading model features.

### A-2. Trade-off: Which monthly charge imputation strategy was selected?

I selected the **plan-level median**, which produced an MAE of ₹50.25. Global median imputation produced ₹187.15 MAE, while global mean imputation produced ₹194.38. Choosing the global median instead would increase average error by ₹136.90 per subscriber; choosing the global mean would increase it by ₹144.13. A global strategy could be preferable if plan-level groups were too small or unreliable, because it would avoid estimating medians from sparse groups.

---

# Part B — Relational Layer and SQL

### B-1. Trade-off: Which database engine would I choose for a 100-million-row nightly job?

For the measured small dataset, pandas was fastest for q07 at 0.006798 seconds, while DuckDB took 0.008483 seconds and SQLite took 0.010518 seconds. For q08, DuckDB took 0.018071 seconds, SQLite 0.046735 seconds, and pandas 0.489341 seconds. I would choose **DuckDB** for a large analytical workload because it performed consistently well across both queries and is designed for analytical processing. These timings are from a small dataset and must not be treated as a 100-million-row benchmark.

The q05 results show 1,501 rows with UNION ALL and 1,261 with UNION, with 240 overlapping records. UNION ALL preserves duplicates and is appropriate when every source record matters. UNION removes duplicates and is appropriate when a distinct combined set is required.

### B-2. What did the five failed database inserts demonstrate?

- **Unknown plan:** The foreign key prevents a subscriber from referencing a plan that does not exist. Without it, subscriber records could refer to invalid plans.
- **Duplicate subscriber ID:** The primary key prevents two subscribers from sharing the same identifier. Without it, joins and customer-level analysis could become ambiguous.
- **Duplicate phone number:** The unique constraint prevents multiple subscriber records from sharing a phone number. Without it, customer identity and communication could be duplicated.
- **Missing subscriber name:** The NOT NULL constraint prevents incomplete subscriber records. Without it, downstream reports and customer-facing workflows could contain missing names.
- **Unknown subscriber in a ticket:** The foreign key prevents tickets from being associated with nonexistent subscribers. Without it, orphan tickets could distort service and churn analysis.

The sixth defaults test also confirmed that a new subscriber receives `India` for country and `0` for support calls when those values are omitted.

---

# Part C — Statistical Evidence

### C-1. What do the five hypothesis tests tell the care team?

All tests use a significance level of 0.05.

**T1 — One-sample t-test**

- H0: Mean closed-ticket resolution time is 24 hours.
- H1: Mean closed-ticket resolution time is different from 24 hours.
- Why this test: It compares one sample mean against a specified reference value.
- Result: Statistic = 7.304, p = 3.44 × 10⁻¹³. Reject H0. The observed average resolution time is significantly different from 24 hours, at approximately 26.07 hours.

**T2 — Independent two-sample t-test**

- H0: Weekday and weekend mean resolution times are equal.
- H1: Weekday and weekend mean resolution times are different.
- Why this test: Weekday and weekend tickets are two independent groups, not paired observations.
- Result: Statistic = −1.341, p = 0.180. Fail to reject H0. The data does not provide sufficient evidence of a difference in average resolution time between weekdays and weekends.

**T3 — Paired t-test**

- H0: The mean difference between agent resolution hours before and after training is zero.
- H1: The mean difference is not zero.
- Why this test: The same 30 agents are measured before and after training, so the observations are paired.
- Result: Statistic = 4.819, p = 4.19 × 10⁻⁵. Reject H0. Resolution times changed significantly after training.

**T4 — One-way ANOVA**

- H0: The four metro cities have equal mean resolution times.
- H1: At least one city's mean resolution time is different.
- Why this test: It compares means across four independent city groups; multiple pairwise tests are not needed for the initial comparison.
- Result: F = 12.381, p = 4.96 × 10⁻⁸. Reject H0. Average resolution times differ across the four cities.

**T5 — Chi-square test of independence**

- H0: Ticket channel mix is independent of metro city.
- H1: Ticket channel mix depends on metro city.
- Why this test: Both city and channel are categorical variables, so a count-table independence test is appropriate rather than a test of means.
- Result: Chi-square = 42.391, df = 6, p = 1.54 × 10⁻⁷. Reject H0. Ticket channel distribution varies by city.

### C-2. Trade-off: What is the cost of increasing sample size?

The measured Type I error rates when the true mean is 24 hours were:

- Sample size 40: 0.0685, or 6.85%.
- Sample size 160: 0.0555, or 5.55%.

At a true mean of 28 hours, the measured statistical power was:

- Sample size 40: 0.2600, or 26.00%.
- Sample size 160: 0.8915, or 89.15%.

Increasing the sample from 40 to 160 improves power substantially, but requires reviewing 120 additional tickets per study. The larger sample is more useful when detecting a real operational change matters more than the additional review effort.

### C-3. What do the three charts communicate?

**City mean resolution bar chart**

- Audience: Care operations managers.
- Message: Mean resolution times differ across the four metro cities: Bengaluru 23.55 hours, Delhi 25.84 hours, Hyderabad 30.12 hours, and Mumbai 25.83 hours.
- Why this chart: Bars make comparisons between city-level averages straightforward. A zero-based y-axis avoids exaggerating the differences.

**Resolution-time histogram**

- Audience: Support managers and analysts.
- Message: Across 3,492 closed tickets, mean resolution time is 26.07 hours, median is 21.90 hours, and skewness is 2.06.
- Why this chart: A histogram shows the distribution, spread, and right-skew that a single average cannot communicate.

**Feature correlation heatmap**

- Audience: Data science and analytics teams.
- Message: The 12 model features have different pairwise correlation relationships that should be examined before interpreting model behaviour.
- Why this chart: A heatmap makes a large correlation matrix easier to scan for clusters and potentially redundant features.

### C-4. Trade-off: Which outlier rule should trigger manual review?

I would use the **IQR 1.5 rule**, which flags 160 tickets for manual review. The stricter IQR 3.0 rule flags only 34 tickets, reducing workload but potentially missing unusually slow cases. The looser IQR 1.0 rule flags 254 tickets, increasing review workload by 94 tickets compared with the selected rule. The z-score 3 rule flags 64 tickets. The IQR 1.5 rule offers a practical balance between review capacity and identifying unusually long resolution times.

---

# Part D — Churn Model, Leakage and Outreach Threshold

### D-1. Which columns represent data leakage?

The two leakage columns are `retention_offer_declined` and `cancellation_reason`.

`retention_offer_declined` records a response to a retention offer, while `cancellation_reason` records information associated with cancellation. These events can occur after the point at which the model is supposed to predict churn. Using them would allow the model to learn from information that would not be available at prediction time.

The leakage experiment supports this concern: the clean model achieved a test AUC of 0.860179, while the model with leakage features achieved 1.000000.

A production safeguard should be a **point-in-time feature availability check**: every feature must be verified as available at or before the prediction timestamp.

### D-2. Trade-off: Which model should be selected?

I would select **Logistic Regression**. It achieved the highest mean cross-validation AUC of 0.878259, with a standard deviation of 0.027868, and mean cross-validation F1 of 0.544661. Its mean training accuracy was 0.902356, reasonably close to its cross-validation accuracy of 0.898429. Its average fit time was only 0.011845 seconds.

I would reject the unrestricted Decision Tree because its training accuracy was 1.000000 while its cross-validation AUC was only 0.670781, indicating substantial overfitting. I would also reject the 100-tree Random Forest as the primary model: its cross-validation AUC was 0.850932, below Logistic Regression, while its training accuracy was 0.999869 and mean fit time was 0.226600 seconds.

Logistic Regression costs some ability to capture complex nonlinear relationships, but offers speed and easier coefficient interpretation.

### D-3. Trade-off: How should class imbalance be handled?

For a retention call list, I would use **class-weighted Logistic Regression**. Its recall was 0.757576 compared with 0.348485 without imbalance handling. Its F1 score also improved from 0.455446 to 0.500000.

The cost is lower accuracy: 0.790795 compared with 0.884937 for the unweighted model. This is an acceptable trade-off when missing a subscriber who is likely to churn is more costly than contacting some additional subscribers who would not churn.

### D-4. Trade-off: What outreach threshold maximizes business value?

The selected threshold is **0.30**, which produced a net value of ₹27,160 on the 478 test subscribers, with 37 true positives, 33 false positives, and 29 false negatives.

The F1-optimal threshold is 0.25, with a net value of ₹26,700. Choosing the net-value threshold therefore gains ₹460 over the F1-optimal threshold.

If contact cost doubles from ₹500 to ₹1,000, the net-value maximum moves to the top of the tested threshold grid, 0.70, with net value of ₹8,880. The grid ends at 0.70, so the result does not establish whether a higher threshold would perform better.

### D-5. What business actions follow from the Logistic Regression coefficients?

1. **Review high-charge subscribers:** `monthly_charges_inr` has a positive coefficient of 0.895100. Higher monthly charges are associated with higher predicted churn risk, so the care team could review plan suitability and value perception for these subscribers.
2. **Investigate usage changes:** `usage_change_pct` has a negative coefficient of −0.939923. Positive usage changes are associated with lower predicted churn risk, so a significant usage decline can be a useful reason to investigate dissatisfaction or disengagement.

The coefficients describe associations in this model; they do not prove that changing a feature will cause churn to rise or fall. They are also coefficients on standardised model inputs, not direct rupee effects.

---

# Part E — Care Assistant

### E-1. Trade-off: How many extraction attempts should be allowed?

I selected **two attempts**. With one attempt, 230 of 300 tickets were accepted and 70 were rejected. Two attempts increased acceptance to 293 and reduced rejection to 7. The additional attempt recovered 63 tickets.

A third attempt recovered no additional tickets, while increasing prompt usage by another 7,012 characters. Two attempts therefore provide a better balance between extraction quality and prompt cost. The accepted extraction results also achieved 100% issue-type agreement in the evaluation.

Prompt cleaning reduced the sample text from 30,747 to 28,469 characters, a reduction of 7.41%.

### E-2. Trade-off: Which RAG configuration was selected?

The selected configuration uses:

- Chunking strategy: Article-level chunks.
- Number of retrieved chunks: 3.
- Similarity threshold: 0.30.
- Number of article chunks: 16.

On the 40-question evaluation, this configuration produced 19 correct answers, 10 correct refusals, 11 over-refusals, zero wrong answers, and zero hallucinations.

The article-level hit-at-1 score was 0.70. Window chunking achieved a slightly higher hit-at-1 score of 0.733, but its top-three retrieval configurations produced more wrong answers. The selected configuration favours answer reliability over answering every question.

The prompt ablation also showed the value of the system rules: the bare prompt produced 16 hallucinations and obeyed 4 injection attempts, while the six-rule prompt produced zero hallucinations and obeyed zero injection attempts.

### E-3. What guard rails were implemented?

The input guard checks for empty messages, messages longer than 300 characters, known instruction-override phrases, and repeated characters. It returns a specific decision for blocked input and allows messages that pass the checks.

The rate limiter permits up to 10 calls within a 60-second window. Denied calls are not counted as successful calls.

The tests passed all 14 guard cases and all 16 rate-limit cases. The RAG system also treats customer text as data rather than instructions and includes explicit rules for grounded answers, refusals, and prompt-injection handling.

These checks reduce common risks but do not prove that every possible malicious or malformed input will be detected.

### E-4. Trade-off: What does the risk-aware queue gain?

The urgency-only queue contains 25 distinct subscribers and has a churn rate of 12.00%. The risk-aware queue contains 23 distinct subscribers and has a churn rate of 60.87%, representing a 4.39× lift over the 13.86% base churn rate.

The urgency-only queue includes 17 Low-risk tickets. The risk-aware ordering pushes these lower so that urgent tickets from High-risk subscribers are prioritised.

I would use the risk-aware queue when the business objective is to reduce churn and the care team has limited calling capacity. I would choose the urgency-only queue instead when immediate service severity, safety, or a strict service-level agreement must take priority over retention probability.

---

# Trade-off Ledger

| Answer | Alternatives compared | Measured numbers and evidence file | Choice | What it costs |
|---|---|---|---|---|
| A-2 | Global mean, global median, plan median | MAE ₹194.38, ₹187.15, ₹50.25 — `imputation_experiment.csv` | Plan median | Requires sufficiently reliable plan-level groups. |
| B-1 | SQLite, pandas, DuckDB | q07: 0.010518, 0.006798, 0.008483 sec; q08: 0.046735, 0.489341, 0.018071 sec — `engine_comparison.csv` | DuckDB for large analytical workloads | Small-data timings do not prove 100-million-row performance. |
| C-2 | Sample sizes 40 and 160 | Type I error: 0.0685 and 0.0555; power at mean 28: 0.2600 and 0.8915 — `error_rates.csv` | 160 tickets | 120 additional tickets to review per study. |
| C-4 | IQR 1.0, IQR 1.5, IQR 3.0, z-score 3 | 254, 160, 34, 64 outliers — `outliers.csv` | IQR 1.5 | Reviews 160 tickets; stricter rules may miss slow cases, looser rules add workload. |
| D-2 | Logistic Regression, Decision Tree, Random Forest | CV AUC: 0.878259, 0.670781, 0.850932 — `model_comparison.csv` | Logistic Regression | Less able to capture complex nonlinear relationships. |
| D-3 | No imbalance handling, class weighting, SMOTE | Recall: 0.348485, 0.757576, 0.742424; accuracy: 0.884937, 0.790795, 0.792887 — `imbalance_comparison.csv` | Class weighting | Lower overall accuracy and more false positives. |
| D-4 | Threshold 0.25 and 0.30; doubled contact cost | Net value ₹26,700 and ₹27,160; doubled-cost maximum ₹8,880 at 0.70 — `threshold_table.csv`, `chosen_threshold.json` | 0.30 at ₹500 contact cost | Threshold depends on business costs; doubled cost moves the optimum to the tested grid's upper boundary. |
| E-1 | One, two, or three extraction attempts | Accepted: 230, 293, 293; rejected: 70, 7, 7 — `extraction_tradeoff.csv` | Two attempts | Seven tickets remain rejected; another retry adds prompt cost without recovery. |
| E-2 | Article/window chunking, k, similarity threshold | Selected article/k=3/0.30: 19 correct, 10 correct refusals, 11 over-refusals, 0 wrong — `retrieval_eval.csv`, `rag_choice.json` | Article-level, k=3, threshold 0.30 | Some answerable questions are refused; hit-at-1 is 0.70. |
| E-4 | Urgency-only and risk-aware queues | Churn rate: 12.00% vs 60.87%; lift 4.39×; 17 Low-risk tickets in urgency-only queue — `queue_evaluation.json` | Risk-aware ordering | Lower-risk tickets can wait longer, which may be inappropriate when service urgency must dominate. |

---

# Decision Memo

I would put a **risk-aware care console** in front of the retention team as a decision-support pilot, not as an autonomous customer decision system.

The Logistic Regression churn model achieved cross-validation AUC of 0.878 and a clean holdout AUC of 0.860. At a 0.30 outreach threshold, the measured net value was ₹27,160. The risk-aware queue reached a 60.87% churn rate compared with a 13.86% base rate, a 4.39× lift. For ticket extraction, two attempts accepted 293 of 300 records. The selected article-level RAG configuration with k=3 and threshold 0.30 achieved zero wrong answers in its 40-question evaluation.

Three risks remain. First, all customer and ticket data is synthetic, so real-world performance and operational impact are unproven. Second, the mock language model and hash-based embedding model are stand-ins, not production-grade language or semantic retrieval systems. Third, the measured results depend on this dataset, evaluation sample, and fixed cost assumptions; leakage, drift, and false positives must be monitored.

The console should therefore support human review, with service urgency taking precedence when required. A real deployment needs representative data, privacy controls, monitoring, and live-system validation.

---

# How to Run

Run all commands from the repository root in PowerShell.

## 1. Set up the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Generate the synthetic data

```powershell
python generate_data.py
```

## 3. Part A — Ingestion and cleaning

```powershell
python part_a_ingest.py
python schema_check.py
python part_a_clean.py
```

## 4. Part B — Database and SQL

```powershell
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

## 5. Part C — Statistical analysis and chart tests

```powershell
python part_c_stats.py
pytest -q tests/test_charts.py | Tee-Object outputs\pytest_charts.txt
```

## 6. Part D — Churn model

```powershell
python part_d_model.py
```

## 7. Part E — Extraction, RAG, guards, app, and queue

```powershell
python part_e_extract.py
python rag.py
python part_e_guards.py
pytest -q tests/test_app.py | Tee-Object outputs\pytest_app.txt
python part_e_queue.py
```

## 8. Run the Streamlit application

```powershell
streamlit run app.py
```

## 9. Run the complete test suite

```powershell
pytest -q
```

## Reproducibility notes

- Python package versions are pinned in `requirements.txt`.
- Random seeds are fixed in the relevant scripts.
- The four provided starter files are committed unchanged.
- `data/care.db`, `.env`, virtual environments, and Python cache files are excluded through `.gitignore`.
- All evaluation outputs are generated by the project scripts under `outputs/`.
- The project runs offline and does not require live API credentials.
- The Streamlit interface is a local demonstration, not a deployed production service.

## Repository

[Public GitHub repository — main branch](https://github.com/magdigit/airtel-care-retention-capstone)
