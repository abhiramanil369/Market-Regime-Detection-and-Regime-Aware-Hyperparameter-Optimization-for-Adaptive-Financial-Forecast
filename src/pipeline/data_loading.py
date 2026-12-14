
import pandas as pd
import glob
import os

# ==========================================
# DATASET PATHS
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

NIFTY_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "nifty50", "nifty50.csv")

STOCKS_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "stocks")

VIX_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "vix", "india_vix.csv")


# ==========================================
# LOAD NIFTY 50
# ==========================================

def load_nifty():

    nifty = pd.read_csv(NIFTY_PATH)

    print("NIFTY 50 loaded:", nifty.shape)

    return nifty


# ==========================================
# LOAD INDIVIDUAL STOCKS
# ==========================================

def load_individual_stocks():

    stock_files = glob.glob(
        os.path.join(STOCKS_DIR, "*.csv")
    )

    if not stock_files:
        raise FileNotFoundError(
            f"No CSV files found in: {STOCKS_DIR}"
        )

    stock_data = []

    for file in sorted(stock_files):

        df = pd.read_csv(file)

        # Extract stock symbol from filename (unifies historical symbol renames)
        symbol = os.path.splitext(
            os.path.basename(file)
        )[0].upper()

        existing_symbol_cols = [
            col for col in df.columns
            if col.strip().lower() == "symbol"
        ]
        if existing_symbol_cols:
            df = df.drop(columns=existing_symbol_cols)

        df["symbol"] = symbol

        stock_data.append(df)

    stocks = pd.concat(
        stock_data,
        ignore_index=True
    )

    print("\nIndividual Stock Dataset")
    print("-" * 40)
    print("Files detected:", len(stock_files))
    print("Companies loaded:", stocks["symbol"].nunique())
    print("Combined shape:", stocks.shape)
    print("Companies:", sorted(stocks["symbol"].unique()))

    return stocks


# ==========================================
# LOAD INDIA VIX
# ==========================================

def load_vix():

    vix = pd.read_csv(VIX_PATH)

    print("India VIX loaded:", vix.shape)

    return vix


# ==========================================
# INSPECT DATASETS
# ==========================================

def inspect_dataset(name, df):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    nifty = load_nifty()

    stocks = load_individual_stocks()

    vix = load_vix()

    inspect_dataset("NIFTY 50", nifty)

    inspect_dataset("INDIVIDUAL STOCKS", stocks)

    inspect_dataset("INDIA VIX", vix)
