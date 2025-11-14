import os
import pandas as pd

NPY_FOLDER = "CSD_SD_npy_small"         # 🔹 Change this to your .npy folder
CSV_FILE = "CSD.csv"      # 🔹 Original CSV file
OUTPUT_CSV = r"CSD_5000.csv" # 🔹 Output CSV (will be created)


def extract_refcode(filename):
    """Extract part before first period from filename."""
    return os.path.basename(filename).split(".")[0]


def main():
    # --- 1️⃣ Validate paths ---
    if not os.path.exists(NPY_FOLDER):
        raise FileNotFoundError(f"❌ NPY folder not found: {NPY_FOLDER}")
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(f"❌ CSV file not found: {CSV_FILE}")

    # --- 2️⃣ Load CSV ---
    df = pd.read_csv(CSV_FILE)
    if "refcode" not in df.columns:
        raise ValueError("❌ CSV file must contain a 'refcode' column.")
    csv_refcodes = set(df["refcode"].astype(str))
    print(f"📄 CSV file contains {len(csv_refcodes)} unique refcodes.")

    # --- 3️⃣ Load .npy filenames ---
    npy_files = [f for f in os.listdir(NPY_FOLDER) if f.endswith(".npy")]
    npy_refcodes = set(extract_refcode(f) for f in npy_files)
    print(f"📂 Found {len(npy_files)} .npy files in folder.")

    # --- 4️⃣ Compare ---
    matches = csv_refcodes & npy_refcodes
    missing_in_csv = npy_refcodes - csv_refcodes
    extra_in_csv = csv_refcodes - npy_refcodes

    print(f"✅ Matching refcodes found: {len(matches)}")
    if extra_in_csv:
        print(f"⚠️ {len(extra_in_csv)} CSV refcodes had no matching .npy file.")
        print("   Examples:", list(extra_in_csv)[:10])
    if missing_in_csv:
        print(f"ℹ️ {len(missing_in_csv)} .npy files have no CSV entry (these are fine).")

    # --- 5️⃣ Filter CSV down to matching refcodes ---
    filtered_df = df[df["refcode"].isin(matches)]
    print(f"\n🧪 Filtered CSV will contain {len(filtered_df)} rows.")

    # --- 6️⃣ Save new CSV ---
    choice = input("Save filtered CSV file? (y/n): ").strip().lower()
    if choice == "y":
        filtered_df.to_csv(OUTPUT_CSV, index=False)
        print(f"✅ Saved filtered CSV to: {OUTPUT_CSV}")
    else:
        print("🚫 Skipped saving filtered CSV.")


if __name__ == "__main__":
    main()
