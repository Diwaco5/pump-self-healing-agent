import pandas as pd
import numpy as np

REQUIRED_COLUMNS = {"pressure_psi", "temp_f"}

def validate_and_clean_telemetry(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validates incoming sensor telemetry against physical engineering bounds.
    Quarantines corrupted rows and returns clean data alongside a data-quality report.
    """
    # 1. Schema Check
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Schema violation: Missing required columns {missing_cols}")

    total_rows = len(df)
    clean_df = df.copy()

    # 2. Coerce non-numeric strings to NaN and drop missing values
    for col in REQUIRED_COLUMNS:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    clean_df = clean_df.dropna(subset=list(REQUIRED_COLUMNS))

    # 3. Physical Engineering Bounds (e.g., Pressure > 0 PSI, Temp between -50F and 1000F)
    valid_mask = (
        (clean_df["pressure_psi"] > 0) & (clean_df["pressure_psi"] < 500) &
        (clean_df["temp_f"] > -50) & (clean_df["temp_f"] < 1000)
    )
    clean_df = clean_df[valid_mask].reset_index(drop=True)

    quarantined_rows = total_rows - len(clean_df)
    corruption_rate = round(quarantined_rows / total_rows, 3) if total_rows > 0 else 1.0

    # 4. Circuit Breaker: Abort if >20% of batch is corrupted
    if corruption_rate > 0.20 or len(clean_df) == 0:
        raise RuntimeError(
            f"Data quality circuit breaker tripped: {corruption_rate*100:.1f}% of telemetry corrupted."
        )

    quality_report = {
        "total_rows": total_rows,
        "valid_rows": len(clean_df),
        "quarantined_rows": quarantined_rows,
        "corruption_rate": corruption_rate,
    }
    return clean_df, quality_report
