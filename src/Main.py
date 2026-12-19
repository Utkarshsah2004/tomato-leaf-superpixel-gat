import argparse
from preprocessing import load_train_test_dataframes
from setup import get_data_dir, setup_environment


def main():
    parser = argparse.ArgumentParser(
        description="Verify Tomato Leaf Disease 10-class train/test directory structure."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to 'Tomato Leaf Disease' folder containing train/ and test/ subdirectories "
        "(defaults to $TOMATO_DATA_DIR or ./data/Tomato Leaf Disease).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    device = setup_environment(seed=args.seed, deterministic=True)
    data_dir = get_data_dir(args.data_dir)
    print(f"Device: {device}")
    print(f"Resolved dataset directory: {data_dir}")

    train_df, test_df, classes = load_train_test_dataframes(data_dir)
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train images: {len(train_df):,} | Test images: {len(test_df):,} | Total: {len(train_df) + len(test_df):,}")


if __name__ == "__main__":
    main()
