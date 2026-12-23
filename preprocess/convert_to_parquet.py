import pandas as pd
import argparse


def csv_to_parquet(input_path: str, output_path: str):
    print("Start converting, this may take a while...")
    df = pd.read_csv(input_path)

    # 设置显示选项，避免截断
    pd.set_option("display.max_colwidth", None)
    # 打印前10行
    print("\nPreview of first 10 rows:")
    print(df["Image Path"].head(20).to_string(index=False))
    # print(df.head(10))
    df.to_parquet(output_path, index=False)
    print("Conversion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a CSV file to Parquet format.")
    parser.add_argument("--input-path", type=str, help="Path to the input CSV file")
    parser.add_argument("--output-path", type=str, help="Path to save the output Parquet file")
    args = parser.parse_args()

    csv_to_parquet(args.input_path, args.output_path)
