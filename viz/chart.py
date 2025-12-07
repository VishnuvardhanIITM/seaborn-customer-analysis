# chart.py
# Seaborn Customer Behavior Analysis

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def generate_data(seed: int = 42, n: int = 400) -> pd.DataFrame:
    """Generate synthetic customer acquisition and lifetime value data."""
    rng = np.random.default_rng(seed)

    channels = np.array(["Email", "Social", "Affiliate", "Paid Search"])
    channel = rng.choice(channels, size=n, p=[0.25, 0.30, 0.20, 0.25])

    # Customer Acquisition Cost (CAC)
    cac = rng.normal(loc=60, scale=15, size=n)
    cac = np.clip(cac, 10, 150)

    # Channel-specific multipliers for CLV
    mult = {"Email": 5.5, "Social": 4.5, "Affiliate": 5.0, "Paid Search": 6.0}
    base_mult = np.array([mult[c] for c in channel])

    # Customer Lifetime Value (CLV)
    clv = cac * base_mult + rng.normal(0, 60, size=n)
    clv = np.clip(clv, 50, 1200)

    return pd.DataFrame(
        {
            "Channel": channel,
            "AcquisitionCost": cac,
            "LifetimeValue": clv,
        }
    )


def main() -> None:
    df = generate_data()

    # Seaborn styling
    sns.set_theme(style="whitegrid", context="talk")

    # 8×8 inches @ 64 dpi → 512×512 pixels
    fig, ax = plt.subplots(figsize=(8, 8))

    # Scatterplot
    sns.scatterplot(
        data=df,
        x="AcquisitionCost",
        y="LifetimeValue",
        hue="Channel",
        style="Channel",
        s=60,
        alpha=0.85,
        ax=ax,
    )

    # 6x CLV guideline
    x_vals = np.linspace(df["AcquisitionCost"].min(), df["AcquisitionCost"].max(), 100)
    ax.plot(
        x_vals,
        6 * x_vals,
        linestyle="--",
        linewidth=1,
        color="gray",
        label="6× CLV guideline",
    )

    ax.set_title("Customer Lifetime Value vs Acquisition Cost by Channel", pad=14)
    ax.set_xlabel("Customer Acquisition Cost ($)")
    ax.set_ylabel("Customer Lifetime Value ($)")

    ax.legend(title="Marketing Channel", loc="upper left", frameon=True)
    fig.tight_layout()

    # This produces 512×512 exactly
    plt.savefig("chart.png", dpi=64)
    plt.close(fig)


if __name__ == "__main__":
    main()
