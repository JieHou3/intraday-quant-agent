from __future__ import annotations

import argparse

from quant_research.downloaders.ibkr import download_ibkr_bars


def main() -> None:
    parser = argparse.ArgumentParser(description="Download recent IBKR historical bars.")
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=91)
    parser.add_argument("--duration", default="30 D")
    parser.add_argument("--bar-size", default="1 min")
    parser.add_argument("--use-rth", action="store_true")
    args = parser.parse_args()
    download_ibkr_bars(
        symbols=args.symbols,
        out_dir=args.out_dir,
        host=args.host,
        port=args.port,
        client_id=args.client_id,
        duration=args.duration,
        bar_size=args.bar_size,
        use_rth=args.use_rth,
    )


if __name__ == "__main__":
    main()

