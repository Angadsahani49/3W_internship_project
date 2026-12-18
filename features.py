"""Shared feature engineering utilities for laptop price prediction."""

from __future__ import annotations

import re
import pandas as pd

CATEGORICAL_FEATURES = [
    "CompanyName",
    "TypeOfLaptop",
    "ScreenResolution",
    "Cpu",
    "Storage_Type",
    "Gpu",
    "OpSys",
]

NUMERIC_FEATURES = [
    "Inches",
    "Weight",
    "Ram_GB",
    "Storage_GB",
    "Touchscreen",
    "IPS",
]

RAW_FEATURE_COLUMNS = [
    "CompanyName",
    "TypeOfLaptop",
    "Inches",
    "ScreenResolution",
    "Cpu",
    "Ram",
    "Memory",
    "Gpu",
    "OpSys",
    "Weight",
]


def parse_ram_gb(ram_value: str) -> int:
    """Extract numeric RAM size in GB from strings like '16GB'."""
    match = re.search(r"(\d+)", str(ram_value))
    return int(match.group(1)) if match else 0


def parse_memory(memory_value: str) -> tuple[int, str]:
    """Extract storage capacity in GB and storage type from strings like '1TB NVMe SSD'."""
    text = str(memory_value).strip()
    match = re.match(r"^(\d+(?:\.\d+)?)\s*(TB|GB)\s+(.+)$", text, flags=re.IGNORECASE)
    if not match:
        return 0, "Unknown"
    amount = float(match.group(1))
    unit = match.group(2).upper()
    storage_type = match.group(3).strip()
    capacity_gb = int(round(amount * 1024)) if unit == "TB" else int(round(amount))
    return capacity_gb, storage_type


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw laptop columns and engineer model-ready features."""
    data = df.copy()

    string_cols = [
        "CompanyName",
        "TypeOfLaptop",
        "ScreenResolution",
        "Cpu",
        "Ram",
        "Memory",
        "Gpu",
        "OpSys",
    ]
    for col in string_cols:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()

    data["Inches"] = pd.to_numeric(data["Inches"], errors="coerce")
    data["Weight"] = pd.to_numeric(data["Weight"], errors="coerce")
    data["Ram_GB"] = data["Ram"].apply(parse_ram_gb)

    parsed_memory = data["Memory"].apply(parse_memory)
    data["Storage_GB"] = parsed_memory.apply(lambda item: item[0])
    data["Storage_Type"] = parsed_memory.apply(lambda item: item[1])

    data["Touchscreen"] = data["ScreenResolution"].str.contains("Touchscreen", case=False, na=False).astype(int)
    data["IPS"] = data["ScreenResolution"].str.contains("IPS", case=False, na=False).astype(int)

    return data[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
