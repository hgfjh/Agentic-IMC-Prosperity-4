from pathlib import Path

from round3_replay import ROOT, main


if __name__ == "__main__":
    main(
        default_round=4,
        default_prices_root=ROOT / "ROUND_4",
        default_days=[1, 2, 3],
        default_output=ROOT / "tasks" / "generated" / "round4_replay.json",
        default_market_trade_lag=1,
        description="Round 4 replay and attribution harness.",
    )
