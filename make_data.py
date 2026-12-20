# -*- coding: utf-8 -*-
"""週足データを取得して判定を計算し、data/*.json に書き出す（GitHub Actionsから週1回実行）。"""
import json
import os
from datetime import datetime

import pandas as pd

import analysis as A

SHOW_WEEKS = 130          # 画面に出す週数（約2年）
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
KEYS = {"日経平均": "nikkei", "S&P500": "sp500", "S&P500（円建て）": "sp500jpy"}


def num(x):
    return None if pd.isna(x) else round(float(x), 2)


def pack(rep):
    s = rep["seasonal"]
    return {
        "close": round(rep["close"], 2),
        "overall": rep["overall"], "color": rep["overall_color"], "score": rep["score"],
        "items": [[l, p, r] for l, p, r in rep["score_items"]],
        "trend": rep["trend"], "rsi": rep["rsi_text"], "bb": rep["bb_text"],
        "candles": [[n, d, k] for n, d, k in rep["candle_patterns"]],
        "charts": [[n, d] for n, d in rep["chart_patterns"]],
        "month": rep["month"],
        "season": ({"signal": s["signal"], "pattern": s["pattern"], "note": s["note"]} if s else None),
        "stats": A.format_stats(rep["stats"], rep["month"]),
    }


def build(name, market):
    df = A.add_indicators(A.download_weekly_data(market))
    live = A.build_analysis(df, market, ref_date=datetime.now(market["tz"]).date())
    prev = float(df["Close"].iloc[-2])
    start = max(len(df) - SHOW_WEEKS, 0)
    candles, weeks = [], []
    for i in range(start, len(df)):
        r = df.iloc[i]
        candles.append({"d": df.index[i].strftime("%Y-%m-%d"),
                        "o": num(r["Open"]), "h": num(r["High"]), "l": num(r["Low"]), "c": num(r["Close"]),
                        "m5": num(r["SMA5"]), "m13": num(r["SMA13"]), "m26": num(r["SMA26"]),
                        "bu": num(r["BB_UPPER"]), "bl": num(r["BB_LOWER"])})
        if i + 1 < 30:
            weeks.append(None)
            continue
        ref = (df.index[i].normalize() + pd.Timedelta(days=4)).date()
        w = pack(A.build_analysis(df.iloc[:i + 1], market, ref_date=ref))
        base = float(df["Close"].iloc[i])
        w["fwd"] = [round((float(df["Close"].iloc[i + h]) / base - 1) * 100, 2) if i + h < len(df) else None
                    for h in A.BACKTEST_HORIZONS]
        weeks.append(w)
    bt = A.compute_backtest(df, market)
    rows = []
    for sec, lab, g in bt["rows"]:
        rows.append([sec, lab, g["n"]] + [[round(g[h][1], 2), round(g[h][2])] if g[h] else None
                                          for h in A.BACKTEST_HORIZONS])
    return {
        "name": name, "unit": market["unit"], "title": market["title_en"], "note": market.get("note", ""),
        "updated": datetime.now(A.JST).strftime("%Y-%m-%d %H:%M JST"),
        "last_week": df.index[-1].strftime("%Y-%m-%d"),
        "change": round(live["close"] - prev, 2), "change_pct": round((live["close"] / prev - 1) * 100, 2),
        "latest": pack(live), "candles": candles, "weeks": weeks,
        "horizons": list(A.BACKTEST_HORIZONS),
        "backtest": {"rows": rows, "corr": {str(k): round(v, 2) for k, v in bt["corr"].items()},
                     "n": bt["n"], "first": bt["first"], "last": bt["last"]},
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    index, failed = {}, []
    for name, market in A.MARKETS.items():
        key = KEYS[name]
        try:
            data = build(name, market)
        except Exception as exc:       # 1市場が失敗しても、他と前回分は残す
            print(f"[失敗] {name}: {exc}")
            failed.append(name)
            continue
        with open(os.path.join(OUT, key + ".json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        print(f"[成功] {name}: {data['last_week']}")
    for name, key in KEYS.items():
        if os.path.exists(os.path.join(OUT, key + ".json")):
            index[key] = name
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    if len(failed) == len(KEYS):
        raise SystemExit("すべての市場で取得に失敗しました")


if __name__ == "__main__":
    main()
