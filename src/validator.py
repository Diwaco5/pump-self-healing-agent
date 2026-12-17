import pandas as pd
import numpy as np

REQUIRED_COLUMNS = {"pressure_psi", "temp_f"}

def validate_and_clean_telemetry(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validates incoming sensor telemetry against physical engineering bounds and unit checks.
    Quarantines corrupted or unit-mismatched rows and returns clean data + quality metrics.
    """
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Schema violation: Missing required columns {missing_cols}")

    total_rows = len(df)
    clean_df = df.copy()

    for col in REQUIRED_COLUMNS:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    clean_df = clean_df.dropna(subset=list(REQUIRED_COLUMNS))

    # Detect unit mismatches (e.g., pressure reported in bar < 20 instead of PSI)
    unit_mismatch_mask = (clean_df["pressure_psi"] > 0) & (clean_df["pressure_psi"] < 20.0)
    unit_mismatch_rows = int(unit_mismatch_mask.sum())

    # Physical Engineering Bounds: 20 <= pressure_psi < 500, -50 < temp_f < 1000
    valid_mask = (
        (clean_df["pressure_psi"] >= 20.0) & (clean_df["pressure_psi"] < 500.0) &
        (clean_df["temp_f"] > -50.0) & (clean_df["temp_f"] < 1000.0)
    )
    clean_df = clean_df[valid_mask].reset_index(drop=True)

    quarantined_rows = total_rows - len(clean_df)
    corruption_rate = round(quarantined_rows / total_rows, 3) if total_rows > 0 else 1.0

    if corruption_rate > 0.20 or len(clean_df) == 0:
        raise RuntimeError(
            f"Data quality circuit breaker tripped: {corruption_rate*100:.1f}% of telemetry corrupted."
        )

    quality_report = {
        "total_rows": total_rows,
        "valid_rows": len(clean_df),
        "quarantined_rows": quarantined_rows,
        "unit_mismatch_rows": unit_mismatch_rows,
        "corruption_rate": corruption_rate,
    }
    return clean_df, quality_report
