import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def run_leakage_safe_split():
    # Automatically find project root (one level up from 'src')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    raw_dir = os.path.join(project_root, "data", "raw")
    metadata_path = os.path.join(raw_dir, "HAM10000_metadata.csv")

    if not os.path.exists(metadata_path):
        print(f"Error: Could not find metadata CSV at {metadata_path}")
        return

    print("Loading metadata CSV...")
    df = pd.read_csv(metadata_path)
    print(f"Total metadata records: {len(df)}")
    print(f"Unique physical lesions: {df['lesion_id'].nunique()}")

    # Map full image path and verify files exist on disk
    images_dir = os.path.join(raw_dir, "images")
    df['image_path'] = df['image_id'].apply(lambda x: os.path.join(images_dir, f"{x}.jpg"))
    df['file_exists'] = df['image_path'].apply(os.path.exists)

    missing_count = (~df['file_exists']).sum()
    print(f"Images missing from 'images' folder: {missing_count}")

    if missing_count > 0:
        print("Warning: Make sure all .jpg files are inside data/raw/images/")

    # Perform Leakage-Safe Split grouped by lesion_id (Requirement R6)[cite: 9, 10]
    print("Running leakage-safe grouped split...")
    splitter_test = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_val_idx, test_idx = next(splitter_test.split(df, groups=df['lesion_id']))

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    splitter_val = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter_val.split(train_val_df, groups=train_val_df['lesion_id']))

    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Assertion proof of no leakage
    assert set(train_df['lesion_id']).isdisjoint(set(val_df['lesion_id'])), "Leakage between Train & Val!"
    assert set(train_df['lesion_id']).isdisjoint(set(test_df['lesion_id'])), "Leakage between Train & Test!"
    assert set(val_df['lesion_id']).isdisjoint(set(test_df['lesion_id'])), "Leakage between Val & Test!"
    print("[SUCCESS] Leakage-safe split verified! No lesion IDs overlap across splits.")

    # Save processed split CSVs
    processed_dir = os.path.join(project_root, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    train_df.to_csv(os.path.join(processed_dir, 'train_split.csv'), index=False)
    val_df.to_csv(os.path.join(processed_dir, 'val_split.csv'), index=False)
    test_df.to_csv(os.path.join(processed_dir, 'test_split.csv'), index=False)

    print(f"Splits saved successfully to {processed_dir}/")
    print(f" - Train samples: {len(train_df)}")
    print(f" - Val samples:   {len(val_df)}")
    print(f" - Test samples:  {len(test_df)}")


if __name__ == "__main__":
    run_leakage_safe_split()