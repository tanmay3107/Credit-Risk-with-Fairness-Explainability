# src/audit_fairness.py
from src.model import make_synthetic_uk_credit_data, train_credit_model


def run_audit() -> None:
    df = make_synthetic_uk_credit_data()
    _, auc, coefs, eval_df = train_credit_model(df)

    print(f"Test ROC-AUC: {auc:.4f}")
    print(f"Standardized Feature Weights (explainability): {coefs}\n")

    slice_summary = eval_df.groupby("age_band", observed=False).agg(
        count=("approved", "count"),
        approval_rate=("approved", "mean"),
        actual_default_rate=("y_true", "mean"),
    )
    print("=== Fairness Slice Audit by Age Band ===")
    print(slice_summary.round(4))

    max_rate = slice_summary["approval_rate"].max()
    min_rate = slice_summary["approval_rate"].min()
    disparate_impact_ratio = round(min_rate / max_rate, 4) if max_rate > 0 else 0.0
    print(f"\nDisparate Impact Ratio (min/max approval): {disparate_impact_ratio}")
    print("Governance note: Under UK GDPR & FCA Consumer Duty, maintain audit logs, "
          "explain adverse decisions clearly, and route borderline cases to human review.")


if __name__ == "__main__":
    run_audit() 