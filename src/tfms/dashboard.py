"""Interactive HTML dashboard of the main results (optional, needs plotly).

Everything is read from the saved metric files and the raw prices, so the dashboard shows exactly
the numbers in the notebook. Plotly is loaded from its CDN, which keeps the file small; open the
HTML in a browser with internet access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import TICKERS, load_prices
from .visualization import HIGHLIGHT, MUTED, NEUTRAL, PALETTE, TICKER_COLORS

STRATEGY_LABELS = {"buy_and_hold_equal_weight": "Buy-and-hold (equal weight)",
                   "vol_target_har_forecast": "Vol targeting, HAR forecast",
                   "vol_target_rolling_20d": "Vol targeting, trailing 20-day vol"}
STRATEGY_COLORS = {"buy_and_hold_equal_weight": NEUTRAL, "vol_target_har_forecast": HIGHLIGHT,
                   "vol_target_rolling_20d": PALETTE[2]}
ORIGINAL_LABELS = {"naive_yesterday_adj_close": "Naive: tomorrow = today",
                   "lstm_original_fixed": "LSTM (original, fixed)",
                   "rf_return_target": "Random Forest, return target",
                   "rf_original_target_fixed": "Random Forest (original, fixed)"}


def _layout(fig, title: str, ytitle: str, yfmt: str | None = None):
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=16)), template="plotly_white",
                      height=430, margin=dict(l=60, r=20, t=60, b=40), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15), font=dict(family="Arial, sans-serif", size=12))
    fig.update_yaxes(title_text=ytitle, tickformat=yfmt, gridcolor="#ececec")
    fig.update_xaxes(gridcolor="#ececec")
    return fig


def build_dashboard(metric_dir: Path | str, data_dir: Path | str, out_path: Path | str) -> Path | None:
    """Write a one-page interactive dashboard; returns its path, or None if plotly is missing."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("plotly not installed: dashboard skipped (pip install plotly)")
        return None
    metric_dir, out_path = Path(metric_dir), Path(out_path)
    figs = []

    # 1. growth of $1 per stock
    fig = go.Figure()
    for t in TICKERS:
        px = load_prices(t, data_dir)["Adj Close"]
        fig.add_trace(go.Scatter(x=px.index, y=px / px.iloc[0], name=t, line=dict(color=TICKER_COLORS[t], width=1.8),
                                 hovertemplate="%{y:.2f}"))
    figs.append(_layout(fig, "Growth of $1, Jan 2020 – Feb 2023, log scale (click a ticker to hide it)", "Growth of $1 (log scale)"))
    fig.update_yaxes(type="log")

    # 2. original models fixed vs naive
    orig = pd.read_csv(metric_dir / "original_models_fixed.csv")
    fig = go.Figure()
    for i, (m, lab) in enumerate(ORIGINAL_LABELS.items()):
        d = orig[orig["model"] == m].set_index("ticker").reindex(TICKERS)
        fig.add_trace(go.Bar(x=TICKERS, y=d["mape_pct"], name=lab,
                             marker_color=[NEUTRAL, HIGHLIGHT, PALETTE[2], PALETTE[1]][i],
                             hovertemplate="%{y:.3f}%"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    figs.append(_layout(fig, "Original models, leaks fixed: next-day price MAPE (lower is better)", "MAPE (%)"))

    # 3. forecasting tasks: model error relative to the naive benchmark
    reg = pd.read_csv(metric_dir / "return_regression.csv").set_index("model")
    vol = pd.read_csv(metric_dir / "volatility_forecast.csv").set_index("model")
    rel_reg = ((reg["rmse_pct"] / reg.loc["naive_zero_return", "rmse_pct"] - 1) * 100).drop("naive_zero_return")
    rel_vol = ((vol["rmse_pct"] / vol.loc["train_mean_absret", "rmse_pct"] - 1) * 100).drop("train_mean_absret")
    nice = lambda m: m.replace("_", " ")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[f"Return: {nice(m)}" for m in rel_reg.index], x=rel_reg, orientation="h", name="Next-day return",
                         marker_color=[NEUTRAL if v >= 0 else HIGHLIGHT for v in rel_reg], hovertemplate="%{x:+.2f}%"))
    fig.add_trace(go.Bar(y=[f"Volatility: {nice(m)}" for m in rel_vol.index], x=rel_vol, orientation="h",
                         name="Next-day volatility", marker_color=[MUTED if v >= 0 else PALETTE[2] for v in rel_vol],
                         hovertemplate="%{x:+.2f}%"))
    fig.add_vline(x=0, line_color="#191919", line_width=1)
    _layout(fig, "RMSE vs benchmark (random walk for returns, constant for volatility; negative = better)",
            "", None).update_layout(hovermode="closest", height=520, showlegend=False)
    fig.update_xaxes(title_text="RMSE change vs benchmark (%)")
    figs.append(fig)

    # 4. volatility targeting across two regimes
    daily = pd.read_csv(metric_dir / "vol_targeting_daily_2021_2023.csv", index_col=0, parse_dates=True)
    eq = (1 + daily).cumprod()
    fig = go.Figure()
    for c in eq.columns:
        fig.add_trace(go.Scatter(x=eq.index, y=eq[c], name=STRATEGY_LABELS.get(c, c),
                                 line=dict(color=STRATEGY_COLORS.get(c, MUTED), width=2,
                                           dash="dash" if c.startswith("buy") else "solid"),
                                 hovertemplate="%{y:.3f}"))
    fig.add_vrect(x0="2022-01-01", x1=str(eq.index[-1].date()), fillcolor=MUTED, opacity=0.15, line_width=0,
                  annotation_text="bear market", annotation_position="top left")
    figs.append(_layout(fig, "Volatility targeting, Jan 2021 – Feb 2023, after 10 bps costs", "Growth of $1"))

    # 5. drawdowns of the same strategies
    dd = eq / eq.cummax() - 1
    fig = go.Figure()
    for c in dd.columns:
        fig.add_trace(go.Scatter(x=dd.index, y=dd[c], name=STRATEGY_LABELS.get(c, c),
                                 line=dict(color=STRATEGY_COLORS.get(c, MUTED), width=1.6,
                                           dash="dash" if c.startswith("buy") else "solid"),
                                 hovertemplate="%{y:.1%}"))
    figs.append(_layout(fig, "Drawdown from the previous peak", "Drawdown", ".0%"))

    win = pd.read_csv(metric_dir / "vol_targeting_by_window.csv")
    win["strategy"] = win["strategy"].map(STRATEGY_LABELS).fillna(win["strategy"])
    table = win[["window", "strategy", "total_return_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct"]].round(2)
    table.columns = ["Window", "Strategy", "Total return %", "Ann. vol %", "Sharpe", "Max drawdown %"]

    parts = [f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False, config={"displaylogo": False})
             for i, f in enumerate(figs)]
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>TFMS: stock forecasting results dashboard</title>
<style>body{{font-family:Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#191919}}
h1{{font-size:24px}} p{{line-height:1.5}} table{{border-collapse:collapse;font-size:13px;margin:8px 0 24px}}
td,th{{border-bottom:1px solid #e3e3e3;padding:5px 10px;text-align:right}} td:nth-child(-n+2),th:nth-child(-n+2){{text-align:left}}
.note{{color:#5f5f5f;font-size:13px}}</style></head><body>
<h1>Financial Market Analytics and Machine Learning for Stock Trend Forecasting</h1>
<p>Five US technology stocks, Jan 2020 – Feb 2023. Out-of-sample results only. Hover for values, drag to zoom,
double-click to reset, click a legend entry to hide a series.</p>
{''.join(parts)}
<h2 style="font-size:18px">Volatility targeting by market regime</h2>
{table.to_html(index=False, border=0, float_format=lambda v: f"{v:.2f}")}
<p class="note">Research backtest: one sector, five surviving stocks, close-to-close execution, flat 10 bps costs,
no taxes. Not investment advice. Source: github.com/huynd2174/TFMS, notebook sections 13–14.</p>
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
