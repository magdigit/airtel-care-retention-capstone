"""Part D: churn model, leakage checks, imbalance and outreach threshold."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DATA = OUT / "subscriber_features.csv"
SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]

def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)

def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    if len(df) != 2388 or df.subscriber_id.duplicated().any():
        raise ValueError("Expected 2,388 unique subscribers in subscriber_features.csv")
    if df.churned.isna().any():
        raise ValueError("Target churned contains missing values")

    base = df[NUMERIC + CATEGORICAL].copy()
    for col in ["tickets_90d", "high_priority_tickets"]:
        base[col] = base[col].fillna(0)
    X = pd.get_dummies(base, columns=CATEGORICAL, drop_first=True).astype(float)
    y = df.churned.astype(int)
    if X.shape[1] != 12:
        raise ValueError(f"Expected 12 features; found {X.shape[1]}: {list(X.columns)}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)

    baseline = {
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, np.zeros(len(y_test), dtype=int))), 4),
        "lazy_recall": 0.0,
    }

    # Leakage scan: nine numeric candidates plus the two post-outcome leakage fields.
    scan_values = {}
    for col in NUMERIC:
        s = pd.to_numeric(df[col], errors="coerce")

        if col in ["tickets_90d", "high_priority_tickets"]:
            s = s.fillna(0)
        else:
            s = s.fillna(s.median())

        scan_values[col] = s.astype(float)
    scan_values["retention_offer_declined"] = pd.to_numeric(df.retention_offer_declined, errors="coerce").fillna(0).astype(float)
    scan_values["cancellation_reason"] = (df.cancellation_reason.notna() & df.cancellation_reason.astype(str).str.strip().ne("")).astype(float)
    scan = []
    for col, values in scan_values.items():
        auc = float(roc_auc_score(y, values))
        auc = max(auc, 1 - auc)
        scan.append({"feature": col, "single_feature_auc": auc, "flagged": bool(auc >= .90)})
    pd.DataFrame(scan).to_csv(OUT / "leakage_scan.csv", index=False)

    leak_X = X.copy()
    leak_X["retention_offer_declined"] = scan_values["retention_offer_declined"].to_numpy()
    leak_X["cancellation_reason"] = scan_values["cancellation_reason"].to_numpy()
    leak_rows = []
    for variant, frame in [("clean", X), ("with_leaks", leak_X)]:
        m = pipeline(LogisticRegression(max_iter=1000, random_state=SEED))
        m.fit(frame.loc[X_train.index], y_train)
        probs = m.predict_proba(frame.loc[X_test.index])[:, 1]
        coef = np.abs(m.named_steps["logisticregression"].coef_[0])
        ix = int(np.argmax(coef))
        leak_rows.append({"variant": variant, "test_auc": float(roc_auc_score(y_test, probs)),
                          "largest_abs_coefficient": float(coef[ix]),
                          "median_abs_other_coefficients": float(np.median(np.delete(coef, ix)))})
    pd.DataFrame(leak_rows).to_csv(OUT / "leakage_model_comparison.csv", index=False)

    # Required 16-model, five-fold training-only comparison.
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=SEED)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=SEED)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=SEED)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=SEED)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=SEED)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=.1, max_depth=3, n_estimators=100, random_state=SEED)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=.5, max_depth=3, n_estimators=100, random_state=SEED)),
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model_rows = []
    for name, estimator in models:
        print(f"Cross-validating {name}...", flush=True)
        result = cross_validate(pipeline(estimator), X_train, y_train, cv=cv,
                                scoring={"f1":"f1", "auc":"roc_auc", "accuracy":"accuracy"},
                                return_train_score=True, n_jobs=1)
        auc_mean = float(np.mean(result["test_auc"]))
        auc_std = float(np.std(result["test_auc"], ddof=1))
        model_rows.append({
            "model": name,
            "cv_f1_mean": float(np.mean(result["test_f1"])),
            "cv_f1_std": float(np.std(result["test_f1"], ddof=1)),
            "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2*auc_std, "cv_auc_high": auc_mean + 2*auc_std,
            "cv_accuracy_mean": float(np.mean(result["test_accuracy"])),
            "train_accuracy_mean": float(np.mean(result["train_accuracy"])),
            "fit_seconds_mean": float(np.mean(result["fit_time"])),
        })
    pd.DataFrame(model_rows).to_csv(OUT / "model_comparison.csv", index=False)

    # Imbalance comparison: imputer/scaler fitted only on training data; SMOTE never touches test.
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    test_scaled = scaler.transform(imputer.transform(X_test))
    imbalance = []
    for name, model in [
        ("none", LogisticRegression(max_iter=1000, random_state=SEED)),
        ("class_weight_balanced", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ]:
        model.fit(train_scaled, y_train)
        pred, prob = model.predict(test_scaled), model.predict_proba(test_scaled)[:, 1]
        imbalance.append({"strategy":name, "accuracy":accuracy_score(y_test,pred),
                          "precision":precision_score(y_test,pred,zero_division=0),
                          "recall":recall_score(y_test,pred,zero_division=0),
                          "f1":f1_score(y_test,pred,zero_division=0), "roc_auc":roc_auc_score(y_test,prob)})
    X_smote, y_smote = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)
    baseline["smote_train_rows"] = int(len(y_smote))
    baseline["smote_train_churners"] = int(y_smote.sum())
    smote_model = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_smote, y_smote)
    pred, prob = smote_model.predict(test_scaled), smote_model.predict_proba(test_scaled)[:, 1]
    imbalance.append({"strategy":"smote", "accuracy":accuracy_score(y_test,pred),
                      "precision":precision_score(y_test,pred,zero_division=0),
                      "recall":recall_score(y_test,pred,zero_division=0),
                      "f1":f1_score(y_test,pred,zero_division=0), "roc_auc":roc_auc_score(y_test,prob)})
    pd.DataFrame(imbalance).to_csv(OUT / "imbalance_comparison.csv", index=False)
    save_json("split_and_baseline.json", baseline)

    # Money-based threshold on the held-out test set using plain logistic regression.
    plain_lr = pipeline(LogisticRegression(max_iter=1000, random_state=SEED)).fit(X_train, y_train)
    test_prob = plain_lr.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for t in np.round(np.arange(.10, .701, .05), 2):
        pred = (test_prob >= t).astype(int)
        tp = int(((pred == 1) & (y_test.to_numpy() == 1)).sum())
        fp = int(((pred == 1) & (y_test.to_numpy() == 0)).sum())
        fn = int(((pred == 0) & (y_test.to_numpy() == 1)).sum())
        threshold_rows.append({"threshold":float(t), "tp":tp, "fp":fp, "fn":fn,
            "precision":precision_score(y_test,pred,zero_division=0),
            "recall":recall_score(y_test,pred,zero_division=0),
            "f1":f1_score(y_test,pred,zero_division=0),
            "net_value_inr":tp*.35*4800 - (tp+fp)*500})
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(OUT / "threshold_table.csv", index=False)
    money_idx = int(np.argmax(threshold_df.net_value_inr.to_numpy()))
    f1_idx = int(np.argmax(threshold_df.f1.to_numpy()))  # first max = lower threshold on ties
    chosen = {"threshold":float(threshold_df.iloc[money_idx].threshold),
              "net_value_inr":float(threshold_df.iloc[money_idx].net_value_inr),
              "f1_optimal_threshold":float(threshold_df.iloc[f1_idx].threshold),
              "net_value_at_f1_optimal_inr":float(threshold_df.iloc[f1_idx].net_value_inr)}
    save_json("chosen_threshold.json", chosen)

    # Standardised coefficients from the training-fitted plain logistic model.
    pd.DataFrame({"feature":list(X.columns),
                  "coefficient":plain_lr.named_steps["logisticregression"].coef_[0]}).to_csv(OUT / "lr_coefficients.csv", index=False)

    # Out-of-fold probabilities for every subscriber, in original feature-table order.
    oof = cross_val_predict(pipeline(LogisticRegression(max_iter=1000, random_state=SEED)), X, y,
                            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
                            method="predict_proba", n_jobs=1)[:, 1]
    threshold = chosen["threshold"]
    bands = np.where(oof >= threshold, "High", np.where(oof >= threshold/2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id":df.subscriber_id.to_numpy(),
                  "churn_probability":np.round(oof,4), "risk_band":bands}).to_csv(OUT / "churn_scores.csv", index=False)
    summary = {"oof_roc_auc":float(roc_auc_score(y,oof)), "threshold":float(threshold),
               "rows_per_band":{}, "churn_rate_per_band":{}}
    for band in ["High", "Medium", "Low"]:
        mask = bands == band
        summary["rows_per_band"][band] = int(mask.sum())
        summary["churn_rate_per_band"][band] = float(y.to_numpy()[mask].mean()) if mask.any() else None
    save_json("churn_scores_summary.json", summary)

    print("\nPART D COMPLETE")
    print("Baseline:", json.dumps(baseline))
    print("\nLeakage scan:\n", pd.read_csv(OUT/"leakage_scan.csv").to_string(index=False))
    print("\nLeakage model comparison:\n", pd.read_csv(OUT/"leakage_model_comparison.csv").to_string(index=False))
    print("\nModel comparison sorted by AUC:\n", pd.read_csv(OUT/"model_comparison.csv").sort_values("cv_auc_mean",ascending=False).to_string(index=False))
    print("\nImbalance comparison:\n", pd.read_csv(OUT/"imbalance_comparison.csv").to_string(index=False))
    print("\nChosen threshold:", json.dumps(chosen))
    print("\nChurn score summary:\n", json.dumps(summary,indent=2))
    print("\nOutputs saved under outputs/")

if __name__ == "__main__":
    main()
