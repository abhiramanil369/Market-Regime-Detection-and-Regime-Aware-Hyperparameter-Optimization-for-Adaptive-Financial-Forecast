import argparse
import os

from src.pipeline.data_loading import (
    load_nifty,
    load_individual_stocks,
    load_vix,
)

from src.pipeline.data_cleaning import (
    clean_nifty,
    clean_stocks,
    clean_vix,
)

DATASETS = {
    "nifty": ("NIFTY 50", load_nifty, clean_nifty, "nifty_cleaned.csv"),
    "stocks": ("Individual stocks", load_individual_stocks, clean_stocks, "stocks_cleaned.csv"),
    "vix": ("India VIX", load_vix, clean_vix, "vix_cleaned.csv"),
}


def main(selected_datasets=None):
    if selected_datasets is None:
        selected_datasets = ["nifty", "stocks", "vix"]

    project_root = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(project_root, "data", "processed", "cleaned")
    os.makedirs(output_dir, exist_ok=True)

    cleaned = {}

    # 1. Load and clean selected datasets
    print("\nLoading and cleaning raw datasets...")
    for key in selected_datasets:
        label, loader, cleaner, filename = DATASETS[key]
        raw_df = loader()
        cleaned_df = cleaner(raw_df)
        cleaned[key] = (label, cleaned_df, filename)

    # 2. Display cleaned dataset summary
    print("\nCleaned dataset summary")
    print("-" * 40)

    for label, df, _ in cleaned.values():
        print(f"{label}: {df.shape[0]:,} rows, {df.shape[1]} columns")

        if "date" in df.columns and not df.empty:
            print(
                "Date range:",
                df["date"].min().strftime("%d-%m-%Y"),
                "to",
                df["date"].max().strftime("%d-%m-%Y"),
            )

        print()

    # 3. Export cleaned datasets in dd-mm-yyyy format
    for _, df, filename in cleaned.values():
        df.to_csv(
            os.path.join(output_dir, filename),
            index=False,
            date_format="%d-%m-%Y",
        )

    print("Cleaned datasets saved successfully in:", output_dir)
    print("Date format in exported CSV files: dd-mm-yyyy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean raw market datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS.keys()),
        default=["nifty", "stocks", "vix"],
        help="Datasets to clean (default: nifty stocks vix)",
    )
    args = parser.parse_args()
    main(args.datasets)
