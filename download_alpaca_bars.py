from __future__ import annotations

import argparse

from quant_research.downloaders.alpaca import download_alpaca_bars


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Alpaca historical stock bars.")
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--start", required=True, help="ISO timestamp, e.g. 2024-01-01T00:00:00Z")
    parser.add_argument("--end", required=True, help="ISO timestamp, e.g. 2024-12-31T23:59:59Z")
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--feed", default="sip", choices=["iex", "sip", "otc"])
    parser.add_argument("--timeframe", default="1Min")
    parser.add_argument("--keys-file", default="Alpaca_API_Keys.txt")
    args = parser.parse_args()
    download_alpaca_bars(
        args.symbols,
        args.start,
        args.end,
        args.out_dir,
        args.timeframe,
        args.feed,
        keys_file=args.keys_file,
    )


if __name__ == "__main__":
    main()
