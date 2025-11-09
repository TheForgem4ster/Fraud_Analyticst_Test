import pandas as pd
from pathlib import Path


DATA_FILE = Path("Test task Fraud Analyst dataset.xlsx")


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)

    df["FraudScoreNum"] = pd.to_numeric(df["FraudScore"], errors="coerce")
    df["Domain"] = df["UserID"].str.lower().str.split("@").str[1]

    return df


def general_analysis(df: pd.DataFrame) -> None:
    """
    1. General analysis:
      - Count unique users and transactions.
      - Identify users with high fraud score (> 60).
    """
    print("=== 1. General analysis ===")
    unique_users = df["UserID"].nunique()
    unique_tx = df["TransactionID"].nunique()
    print(f"Unique users:        {unique_users}")
    print(f"Unique transactions: {unique_tx}")

    high_fraud = df[df["FraudScoreNum"] > 60]

    high_users = (
        high_fraud[["UserID", "FraudScoreNum"]]
        .drop_duplicates()
        .sort_values("FraudScoreNum", ascending=False)
    )

    print("\nUsers with high FraudScore (> 60):")
    for _, row in high_users.iterrows():
        print(f"  {row['UserID']:35s}  score={row['FraudScoreNum']:.1f}")

    return high_fraud


def grouping_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    2. Grouping & Patterns:
      - top-3 most frequent combinations of (device type + operating system + browser)
      - Calculate the average fraud score for each combination.
    """
    print("\n=== 2. Grouping and patterns ===")

    group_cols = ["DeviceType", "OperatingSystem", "Browser"]
    combo = (
        df.groupby(group_cols)
        .agg(
            count=("TransactionID", "size"),
            avg_fraud=("FraudScoreNum", "mean"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )

    print("Top-3 most frequent combinations (device + OS + browser):")
    top3 = combo.head(3)
    for _, row in top3.iterrows():
        print(
            f"  {row['DeviceType']:7s} | "
            f"{row['OperatingSystem']:12s} | "
            f"{row['Browser']:8s} -> "
            f"tx_count={row['count']}, "
            f"avg_FraudScore={row['avg_fraud']:.2f}"
        )

    print(
        "\nFull combinations table with average FraudScore "
        "was saved to 'device_os_browser_stats.csv'"
    )
    combo.to_csv("device_os_browser_stats.csv", index=False)

    return combo

def country_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    2. Grouping & Patterns:
      - (Optional). Write a query that groups users by country and returns number of users per
      country and average fraud score per country (rounded to one decimal place)
    """
    print("\n=== 2 (optional). Users by country ===")

    country_agg = (
        df.groupby("Country")
          .agg(
              user_count=("UserID", "nunique"),
              avg_fraud=("FraudScoreNum", "mean"),
          )
          .reset_index()
    )

    country_agg["avg_fraud"] = country_agg["avg_fraud"].round(1)

    country_agg = country_agg.sort_values("user_count", ascending=False)

    print("Users per country and average FraudScore:")
    for _, row in country_agg.iterrows():
        print(
            f"  {row['Country']:10s} -> users={row['user_count']}, "
            f"avg_FraudScore={row['avg_fraud']:.1f}"
        )

    country_agg.to_csv("country_fraud_stats.csv", index=False)
    print("\nCountry-level stats were saved to 'country_fraud_stats.csv'")

    return country_agg


def anomaly_detection(df: pd.DataFrame) -> None:
    """
    3. Anomaly Detection
      - Detect unusual browsers, domains, or names.
      - Check if those anomalies correlate with high fraud score values.
    """
    print("\n=== 3. Anomaly detection ===")

    overall_mean = df["FraudScoreNum"].mean()
    print(f"Overall average FraudScore for the dataset: {overall_mean:.2f}")
    print("\n3.1 Unusual browsers")

    browser_counts = df["Browser"].value_counts()
    print("Browser frequencies:")
    print(browser_counts)
    rare_browsers = browser_counts[browser_counts < 5].index.tolist()
    print("\nRare (unusual) browsers:", ", ".join(rare_browsers))

    mask_rare_browser = df["Browser"].isin(rare_browsers)
    rare_browser_stats = df[mask_rare_browser]["FraudScoreNum"].mean()
    print(
        "Average FraudScore for transactions with rare browsers: "
        f"{rare_browser_stats:.2f}"
    )

    print("Sample transactions with rare browsers:")
    print(
        df.loc[mask_rare_browser, ["UserID", "Browser", "FraudScoreNum"]]
        .dropna(subset=["FraudScoreNum"])
        .sort_values("FraudScoreNum", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    print("\n3.2 Suspicious email domains")

    domain_counts = df["Domain"].value_counts()
    print("Domain frequencies:")
    print(domain_counts)

    common_domains = {
        "gmail.com",
        "yahoo.com",
        "outlook.com",
        "icloud.com",
        "mail.com",
        "protonmail.com",
    }

    suspicious_domains = []

    for d in domain_counts.index:
        if d not in common_domains:
            suspicious_domains.append(d)

    print("\nSuspicious domains:", ", ".join(suspicious_domains))

    mask_susp_domain = df["Domain"].isin(suspicious_domains)
    susp_domain_mean = df[mask_susp_domain]["FraudScoreNum"].mean()
    print(
        "Average FraudScore for suspicious domains: "
        f"{susp_domain_mean:.2f}"
    )

    print("Sample users with suspicious domains:")
    print(
        df.loc[mask_susp_domain, ["UserID", "Domain", "FraudScoreNum"]]
        .dropna(subset=["FraudScoreNum"])
        .sort_values("FraudScoreNum", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    print("\n3.3 Weird full names (not only letters and spaces)")

    mask_weird_name = df["UserFullName"].str.contains(r"[^A-Za-z\s]", na=False)
    weird_names = df[mask_weird_name]

    if not weird_names.empty:
        weird_mean = weird_names["FraudScoreNum"].mean()
        print(
            "Number of records with weird names: "
            f"{len(weird_names)}, average FraudScore: {weird_mean:.2f}"
        )
        print("Sample weird names:")
        print(
            weird_names[["UserID", "UserFullName", "FraudScoreNum"]]
            .sort_values("FraudScoreNum", ascending=False)
            .to_string(index=False)
        )
    else:
        print("No weird names detected.")


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Data file {DATA_FILE} was not found in the current directory"
        )

    df = load_data(DATA_FILE)

    # 1. General Analysis
    high_fraud = general_analysis(df)

    # 2. Grouping & Patterns
    grouping_patterns(df)
    # 2 (optional)
    country_stats(df)

    # 3. Anomaly Detection
    anomaly_detection(df)


if __name__ == "__main__":
    main()
