import numpy as np
import pandas as pd

def add_features(df):
    df = df.copy()

    safe_tenure = df["tenure"].replace(0, np.nan)
    df["charges_per_tenure_month"] = df["TotalCharges"] / safe_tenure

    df["has_support"] = (
        (df["OnlineSecurity"] == "Yes") |
        (df["TechSupport"] == "Yes")
    ).astype(int)

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 36, np.inf],
        labels=["0-12", "12-24", "24-36", "36+"]
    )

    return df
