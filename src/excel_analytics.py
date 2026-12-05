"""Local Excel/CSV analytics helpers. No LLM/API calls are made here."""

from pathlib import Path
import pandas as pd


def load_tabular_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return {"CSV": pd.read_csv(path)}
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=None)
    raise ValueError("Analytics supports only CSV, XLSX, and XLS files.")


def analyze_dataframe(frame, top_n=10):
    if frame is None or frame.empty:
        raise ValueError("The selected sheet has no data rows.")
    frame = frame.copy()
    frame.columns = [str(col) for col in frame.columns]

    numeric = frame.select_dtypes(include="number")
    categorical = frame.select_dtypes(exclude="number")
    summary = {
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "numeric_columns": list(numeric.columns),
        "categorical_columns": list(categorical.columns),
        "numeric_summary": numeric.describe().round(3).to_dict()
            if not numeric.empty else {},
        "missing_by_column": frame.isna().sum().astype(int).to_dict(),
        "correlation": numeric.corr().round(3) if len(numeric.columns) >= 2 else None,
        "category_summaries": {},
    }

    for col in categorical.columns[:8]:
        counts = (
            frame[col].fillna("(missing)").astype(str)
            .value_counts().head(top_n)
        )
        summary["category_summaries"][col] = {
            str(key): int(value) for key, value in counts.items()
        }

    return summary


def build_analytics_markdown(filename, sheet_name, summary):
    lines = [
        f"# Spreadsheet Analytics Report: {filename}",
        f"**Sheet:** {sheet_name}",
        "",
        "## Dataset overview",
        f"- Rows: {summary['rows']}",
        f"- Columns: {summary['columns']}",
        f"- Missing cells: {summary['missing_cells']}",
        f"- Duplicate rows: {summary['duplicate_rows']}",
        "",
        "## Numeric columns",
    ]
    if summary["numeric_summary"]:
        for col, stats in summary["numeric_summary"].items():
            lines.append(f"### {col}")
            for stat, value in stats.items():
                lines.append(f"- {stat}: {value}")
    else:
        lines.append("No numeric columns were detected.")

    lines += ["", "## Missing values by column"]
    for col, count in summary["missing_by_column"].items():
        lines.append(f"- {col}: {count}")

    lines += ["", "## Most frequent categorical values"]
    if summary["category_summaries"]:
        for col, values in summary["category_summaries"].items():
            lines.append(f"### {col}")
            for value, count in values.items():
                lines.append(f"- {value}: {count}")
    else:
        lines.append("No categorical columns were detected.")

    if summary["correlation"] is not None:
        lines += ["", "## Numeric correlation matrix", "",
                  summary["correlation"].to_markdown()]
    lines += [
        "",
        "> This report describes the selected sheet's data. Check column meanings "
        "and data quality before drawing business or academic conclusions.",
    ]
    return "\n".join(lines)
