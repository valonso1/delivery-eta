"""Score simple baselines for delivery-time prediction."""
import os

import pandas as pd
from sqlalchemy import create_engine

DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://olist:olist@localhost:5432/olist")


def load_orders() -> pd.DataFrame:
    engine = create_engine(DB_URL)
    df = pd.read_sql("SELECT * FROM features.order_delivery", engine)
    return df.astype({"delivery_days": float, "estimated_days": float})


def score(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    error = predicted - actual
    return {
        "mae_days": error.abs().mean(),
        "bias_days": error.mean(),  # positive = predictions too long
        "std_days":error.std(),
        "late_share": (actual > predicted).mean(),
    }


def main() -> None:
    df = load_orders()
    actual = df["delivery_days"]
    baselines = {
        "platform_estimate": df["estimated_days"],
        "overall_average": pd.Series(actual.mean(), index=df.index),
    }
    results = pd.DataFrame({name: score(actual, pred) for name, pred in baselines.items()}).T
    print(f"{len(df):,} delivered orders\n")
    print(results.round(3))


if __name__ == "__main__":
    main()