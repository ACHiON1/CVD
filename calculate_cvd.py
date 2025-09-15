import pandas as pd
import numpy as np
import os

# --- CONFIGURATION ---
# Based on your file, these are the correct column names.
# No more editing is needed.

INPUT_CSV_PATH = '/Users/siddhardh/USDCHF_CVD/USDCHF_Ticks_2020.01.01_2025.09.14.csv'

# Source columns from your CSV
TIMESTAMP_COL = 'Time (EET)'
ASK_PRICE_COL = 'Ask'
BID_PRICE_COL = 'Bid'
ASK_VOL_COL = 'AskVolume'
BID_VOL_COL = 'BidVolume'

# Only the 5-minute timeframe will be generated.
TIME_FRAMES = ['5T']

# --- ADVANCED CONFIGURATION ---
CHUNK_SIZE = 1_000_000  # Process 1 million ticks at a time
# --- END OF CONFIGURATION ---


def process_large_csv():
    """
    Handles large CSV files by processing them in chunks to avoid memory errors.
    """
    output_dir = os.path.dirname(INPUT_CSV_PATH)
    delta_file_path = os.path.join(output_dir, 'intermediate_deltas.csv')
    
    print(f"STEP 1: Processing large file in chunks of {CHUNK_SIZE:,} rows...")

    # Define the columns to load from the source file
    source_cols = [TIMESTAMP_COL, ASK_PRICE_COL, BID_PRICE_COL, ASK_VOL_COL, BID_VOL_COL]
    
    try:
        chunk_iterator = pd.read_csv(
            INPUT_CSV_PATH,
            usecols=source_cols,
            parse_dates=[TIMESTAMP_COL],
            index_col=TIMESTAMP_COL,
            chunksize=CHUNK_SIZE
        )
    except ValueError as e:
        print(f"\n❌ ERROR: A column name was not found. Please double-check the configuration.")
        print(f"Pandas Error: {e}")
        return None

    is_first_chunk = True
    last_price = None

    for i, chunk in enumerate(chunk_iterator):
        print(f"  Processing chunk {i+1}...")
        chunk.sort_index(inplace=True)

        # --- DATA PREPARATION ---
        # 1. Calculate a midpoint price from Bid and Ask
        chunk['price'] = (chunk[BID_PRICE_COL] + chunk[ASK_PRICE_COL]) / 2
        # 2. Calculate total volume from Bid and Ask volumes
        chunk['volume'] = chunk[BID_VOL_COL] + chunk[ASK_VOL_COL]
        # --- END OF PREPARATION ---

        if not is_first_chunk:
            first_price_in_chunk = chunk['price'].iloc[0]
            chunk['price'].iloc[0] = last_price
            price_diff = chunk['price'].diff()
            chunk['price'].iloc[0] = first_price_in_chunk
        else:
            price_diff = chunk['price'].diff()

        direction = np.sign(price_diff)
        direction[direction == 0] = np.nan
        direction = direction.ffill().fillna(0)
        chunk['delta'] = direction * chunk['volume']
        last_price = chunk['price'].iloc[-1]
        
        if is_first_chunk:
            chunk[['delta']].to_csv(delta_file_path, mode='w', header=True)
            is_first_chunk = False
        else:
            chunk[['delta']].to_csv(delta_file_path, mode='a', header=False)

    print(f"\nSuccessfully created intermediate delta file at: {delta_file_path}")
    return delta_file_path


def calculate_cvd_and_resample(delta_file_path):
    """
    Reads the delta file, calculates final CVD, and resamples.
    """
    print("\nSTEP 2: Calculating CVD and resampling from the intermediate file...")
    delta_data = pd.read_csv(delta_file_path, parse_dates=[TIMESTAMP_COL], index_col=TIMESTAMP_COL)
    delta_data['cvd'] = delta_data['delta'].cumsum()

    print("  Loading price data for OHLC bars...")
    price_data_raw = pd.read_csv(
        INPUT_CSV_PATH, 
        usecols=[TIMESTAMP_COL, ASK_PRICE_COL, BID_PRICE_COL],
        parse_dates=[TIMESTAMP_COL],
        index_col=TIMESTAMP_COL
    )
    # Calculate midpoint price for the final OHLC bars
    price_data = (price_data_raw[ASK_PRICE_COL] + price_data_raw[BID_PRICE_COL]) / 2
    price_data.name = "price"

    combined_data = pd.concat([price_data, delta_data], axis=1).dropna()
    output_dir = os.path.dirname(delta_file_path)

    for tf in TIME_FRAMES:
        print(f"--- Resampling for {tf} timeframe ---")
        price_ohlc = combined_data['price'].resample(tf).ohlc()
        volume_delta = combined_data['delta'].resample(tf).sum()
        volume_delta.name = "Volume_Delta"
        cvd_ohlc = combined_data['cvd'].resample(tf).agg(['first', 'max', 'min', 'last'])
        cvd_ohlc.columns = ['CVD_Open', 'CVD_High', 'CVD_Low', 'CVD_Close']
        final_df = pd.concat([price_ohlc, volume_delta, cvd_ohlc], axis=1).dropna()
        base_filename = os.path.splitext(os.path.basename(INPUT_CSV_PATH))[0]
        output_filename = f"{base_filename}_CVD_{tf}.csv"
        output_path = os.path.join(output_dir, output_filename)
        final_df.to_csv(output_path)
        print(f"✅ Successfully saved {tf} data to: {output_path}\n")


def main():
    """Main function to run the two-step process."""
    if not os.path.exists(INPUT_CSV_PATH):
        print(f"ERROR: The file was not found at the path: {INPUT_CSV_PATH}")
        return

    intermediate_file = process_large_csv()
    if intermediate_file:
        calculate_cvd_and_resample(intermediate_file)
        print("All tasks completed!")


if __name__ == "__main__":
    main()