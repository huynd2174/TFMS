"""Walk-forward backtest of every model on every ticker. Writes reports/*.csv, *.json and *.png."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tfms.backtest import walk_forward_predict  # noqa: E402
from tfms.data import TICKERS, load_prices  # noqa: E402
from tfms.features import build_features  # noqa: E402
from tfms.metrics import diebold_mariano, direction_binomial_p, evaluate  # noqa: E402
from tfms.models import make_models  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2022-01-03")
    ap.add_argument("--step", type=int, default=21, help="refit every N trading days")
    ap.add_argument("--tickers", nargs="*", default=list(TICKERS))
    args = ap.parse_args()

    out = ROOT / "reports" / "per_ticker_backtest"
    out.mkdir(parents=True, exist_ok=True)
    rows, all_preds = [], []
    for ticker in args.tickers:
        table = build_features(load_prices(ticker))
        for name, model in make_models().items():
            pred = walk_forward_predict(model, table, args.test_start, args.step)
            err = pred["close"] - pred["prev_close"] * (1 + pred["pred_ret"])
            if name == "naive_last_close":
                naive_err = err
            dm, dm_p = diebold_mariano(err, naive_err) if name != "naive_last_close" else (float("nan"), float("nan"))
            rows.append({"ticker": ticker, "model": name, **evaluate(pred),
                         "dm_stat_vs_naive": dm, "dm_p_vs_naive": dm_p,
                         "direction_p_vs_coinflip": direction_binomial_p(pred["target_ret"], pred["pred_ret"])})
            all_preds.append(pred.assign(ticker=ticker, model=name))
            print(f"{ticker:5s} {name:18s} MAPE {rows[-1]['price_mape_pct']:.3f}%  dir {rows[-1]['direction_acc_pct']:.1f}%")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics_by_ticker.csv", index=False, float_format="%.4f")
    pd.concat(all_preds).to_csv(out / "predictions.csv", float_format="%.6f")

    summary = (
        metrics.groupby("model")[["price_mape_pct", "price_rmse", "price_r2", "return_r2",
                                   "direction_acc_pct", "long_flat_return_pct"]]
        .mean()
        .sort_values("price_mape_pct")
    )
    summary.to_csv(out / "metrics_summary.csv", float_format="%.4f")
    print("\nAverage over tickers:\n" + summary.to_string(float_format=lambda v: f"{v:.3f}"))

    base = summary.loc["naive_last_close", "price_mape_pct"]
    best = summary.index[0]
    (out / "summary.json").write_text(json.dumps({
        "test_start": args.test_start,
        "test_end": str(pd.concat(all_preds).index.max().date()),
        "refit_every_days": args.step,
        "best_model_by_mape": best,
        "best_mape_pct": round(float(summary.loc[best, "price_mape_pct"]), 4),
        "naive_mape_pct": round(float(base), 4),
        "models_beating_naive": [m for m in summary.index if summary.loc[m, "price_mape_pct"] < base],
        "buy_hold_return_pct_by_ticker": metrics.drop_duplicates("ticker").set_index("ticker")["buy_hold_return_pct"].round(2).to_dict(),
    }, indent=2))

    # Chart 1: MAPE vs naive per ticker
    pivot = metrics.pivot(index="ticker", columns="model", values="price_mape_pct")[summary.index]
    ax = pivot.plot(kind="bar", figsize=(10, 5), width=0.8)
    ax.set_ylabel("Next-day price MAPE (%)")
    ax.set_title(f"Walk-forward test {args.test_start} onward: lower is better")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out / "mape_by_ticker.png", dpi=120)
    plt.close()

    # Chart 2: AAPL actual vs best model
    p = pd.concat(all_preds)
    a = p[(p.ticker == args.tickers[0]) & (p.model == best)]
    plt.figure(figsize=(11, 4.5))
    plt.plot(a.index, a["close"], label="Actual close", lw=1.4)
    plt.plot(a.index, a["prev_close"] * (1 + a["pred_ret"]), label=f"Predicted ({best})", lw=1, alpha=0.8)
    plt.title(f"{args.tickers[0]}: next-day forecast, walk-forward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "forecast_example.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
