# -*- coding: utf-8 -*-
"""週足パターン判定ロジック（画面なし）。投資分析_v3.py から画面部分を除いたもの。"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

JST = ZoneInfo("Asia/Tokyo")

# ============================================================
# 基本設定
# ============================================================

PERIOD = "10y"
INTERVAL = "1wk"
JST = ZoneInfo("Asia/Tokyo")

# 切り替え可能な市場。週足の「完成」判定は各市場の現地時間・引け時刻で行う。
MARKETS = {
    "日経平均": {
        "ticker": "^N225",
        "tz": ZoneInfo("Asia/Tokyo"),
        "close": (15, 30),
        "unit": "円",
        "title_en": "Nikkei 225 Weekly Candlestick",
        "use_calendar": True,    # 添付資料の月別カレンダーを適用
    },
    "S&P500": {
        "ticker": "^GSPC",
        "tz": ZoneInfo("America/New_York"),
        "close": (16, 0),
        "unit": "pt",
        "title_en": "S&P 500 Weekly Candlestick",
        "use_calendar": False,   # 資料は日経平均向けなので適用しない
    },
    "S&P500（円建て）": {
        "ticker": "^GSPC",
        "fx_ticker": "USDJPY=X",  # 日次終値で換算してから週足にまとめる
        "tz": ZoneInfo("America/New_York"),
        "close": (16, 0),
        "unit": "円",
        "title_en": "S&P 500 in JPY Weekly Candlestick (approx.)",
        "use_calendar": False,
        "note": "ドル円の日次終値で換算した近似値（日中の為替変動は反映されません）",
    },
}
DEFAULT_MARKET = "日経平均"

# ---- 総合評価スコアの重み（ここを書き換えて調整できます。0にすると無効） ----
WEIGHTS = {
    "trend": 1.0,    # 移動平均の並び（上昇+2／下降−2／中期線割れ−1）
    "rsi": 1.0,      # RSI（逆張り視点：売られすぎ+1／買われすぎ−1）
    "bb": 1.0,       # ボリンジャーバンド（同上）
    "candle": 1.0,   # ローソク足（強気−弱気の個数、±2が上限）
    "chart": 1.0,    # チャート形状（下のCHART_PATTERN_POINTS、±2が上限）
    "season": 1.0,   # 月別カレンダー（日経平均のみ。買え+1／売れ−1）
}
CHART_PATTERN_POINTS = {
    "上昇ウェッジ候補": -1,
    "上昇チャネル／フラッグ候補": 1,
    "下降ウェッジ候補": 1,
    "下降チャネル／ベアフラッグ候補": -1,
    "シンメトリカルトライアングル候補": 0,
    "上昇トライアングル候補": 1,
    "下降トライアングル候補": -1,
    "ダブルトップ候補": -1,
    "ダブルボトム候補": 1,
}
OVERALL_ORDER = ["強気優勢", "やや強気", "拮抗", "やや弱気", "弱気優勢"]

# 反転系ローソク足の前提：直前CONTEXT_WEEKS週の終値が±CONTEXT_PCT%以上動いていること
CONTEXT_WEEKS = 4
CONTEXT_PCT = 2.0

# バックテストで見る「判定から何週後か」
BACKTEST_HORIZONS = (4, 8, 13)

# 添付資料1枚目の月別カレンダーを転記
# 「買え／待て／売れ」は資料に記載された表現を維持しています。
SEASONAL_RULES = {
    1:  {"signal": "買え", "pattern": "上昇フラッグ",       "note": "年始の大口仕込み"},
    2:  {"signal": "待て", "pattern": "三角持ち合い",       "note": "決算・金利・指標で荒れやすい"},
    3:  {"signal": "売れ", "pattern": "下降ダイヤモンド",   "note": "決算で手仕舞い活発"},
    4:  {"signal": "買え", "pattern": "V字型アップ",        "note": "新年度資金が流入しやすい"},
    5:  {"signal": "売れ", "pattern": "三尊",               "note": "天井をつけやすい"},
    6:  {"signal": "待て", "pattern": "ボックス",           "note": "上半期の調整期"},
    7:  {"signal": "売れ", "pattern": "スパイクトップ",     "note": "本決算に向けた売り"},
    8:  {"signal": "買え", "pattern": "トリプルボトム",     "note": "夏枯れ相場"},
    9:  {"signal": "売れ", "pattern": "ダブルトップ",       "note": "夏の反動で反発しやすい"},
    10: {"signal": "買え", "pattern": "逆三尊",             "note": "年末に向けた本仕込み"},
    11: {"signal": "買え", "pattern": "上昇トライアングル", "note": "一発狙いの勝負月"},
    12: {"signal": "売れ", "pattern": "下降フラッグ",       "note": "年末締めの利確ラッシュ"},
}


# ============================================================
# データ取得
# ============================================================

def get_last_completed_friday(market):
    """その市場の現地時間で、直近の完了済み金曜日の日付を返す。"""
    now = datetime.now(market["tz"])
    today = now.date()
    days_since_friday = (today.weekday() - 4) % 7
    last_friday = today - timedelta(days=days_since_friday)
    # 金曜日の引け前なら、前週金曜日までを完成済みとする
    if today.weekday() == 4 and (now.hour, now.minute) < market["close"]:
        last_friday -= timedelta(days=7)
    return last_friday


def _fetch(ticker, interval):
    """Yahoo Financeから1銘柄を取得して、列と欠損を整える。"""
    raw = yf.download(
        ticker,
        period=PERIOD,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if raw is None or raw.empty:
        raise RuntimeError(f"{ticker} の株価データを取得できませんでした。時間をおいて再試行してください。")

    # yfinanceのバージョンによってMultiIndex列になる場合に対応
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise RuntimeError("取得データに必要な列がありません: " + ", ".join(missing))

    df = raw[required].copy()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def download_weekly_data(market):
    """Yahoo Financeから週足を取得し、未完成の週を除外する。
    fx_ticker がある市場は、日足を為替で換算してから週足にまとめる。"""
    if market.get("fx_ticker"):
        usd = _fetch(market["ticker"], "1d")
        fx = _fetch(market["fx_ticker"], "1d")["Close"]
        fx = fx[~fx.index.duplicated(keep="last")].sort_index()
        rate = fx.reindex(fx.index.union(usd.index)).ffill().reindex(usd.index).bfill()
        daily = usd.copy()
        for col in ("Open", "High", "Low", "Close"):
            daily[col] = usd[col] * rate
        # 月曜始まりの週にまとめる（Yahooの週足インデックスと同じ並び）
        df = daily.resample("W-MON", closed="left", label="left").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        )
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
    else:
        df = _fetch(market["ticker"], INTERVAL)

    # Yahooの週足インデックスは通常週の開始日（月曜日）。
    # その週の金曜日が直近の完了済み金曜日以前の足だけを採用する。
    last_friday = pd.Timestamp(get_last_completed_friday(market))
    week_end = df.index.normalize() + pd.Timedelta(days=4)
    df = df.loc[week_end <= last_friday]

    if len(df) < 30:
        raise RuntimeError("分析に必要な週足データが不足しています。")

    return df


# ============================================================
# 指標・ローソク足判定
# ============================================================

def add_indicators(df):
    out = df.copy()
    close = out["Close"]
    out["SMA5"] = close.rolling(5).mean()
    out["SMA13"] = close.rolling(13).mean()
    out["SMA26"] = close.rolling(26).mean()
    out["STD26"] = close.rolling(26).std()
    out["BB_UPPER"] = out["SMA26"] + 2 * out["STD26"]
    out["BB_LOWER"] = out["SMA26"] - 2 * out["STD26"]
    out["RSI14"] = calculate_rsi(close, 14)
    return out


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def candle_parts(row):
    o, h, l, c = map(float, [row["Open"], row["High"], row["Low"], row["Close"]])
    body = abs(c - o)
    total = max(h - l, 1e-9)
    upper = h - max(o, c)
    lower = min(o, c) - l
    return o, h, l, c, body, total, upper, lower


def prior_return_pct(df, end_pos, lookback=CONTEXT_WEEKS):
    """end_pos（-1が最新足）の終値が、lookback週前の終値から何%動いたか。足りなければNone。"""
    end = len(df) + end_pos
    start = end - lookback
    if start < 0 or end < 0 or end >= len(df):
        return None
    c0 = float(df["Close"].iloc[start])
    c1 = float(df["Close"].iloc[end])
    return (c1 / c0 - 1) * 100


def detect_candlestick_patterns(df):
    """直近の週足を対象に、代表的な形を判定する。
    反転系（ハンマー・包み足・明星など）は、直前の流れが前提に合うときだけ判定に使う。
    形だけ一致して前提に合わないものは「対象外」として残す（点数には入れない）。"""
    results = []
    if len(df) < 4:
        return results

    last = df.iloc[-1]
    prev = df.iloc[-2]
    o, h, l, c, body, total, upper, lower = candle_parts(last)
    po, ph, pl, pc, pbody, ptotal, pupper, plower = candle_parts(prev)

    prior = prior_return_pct(df, -2)        # 直近足の直前までの流れ
    prior_star = prior_return_pct(df, -3)   # 3本パターンの1本目までの流れ

    def after_fall(r):
        return r is not None and r <= -CONTEXT_PCT

    def after_rise(r):
        return r is not None and r >= CONTEXT_PCT

    def add_reversal(name, desc, kind, ctx_ok, ctx_value):
        if ctx_ok:
            results.append((name, f"{desc}（直前{CONTEXT_WEEKS}週：{ctx_value:+.1f}%）", kind))
        else:
            shown = "算出不可" if ctx_value is None else f"{ctx_value:+.1f}%"
            need = "下落" if kind == "強気候補" else "上昇"
            results.append((
                name,
                f"形は一致しますが、直前{CONTEXT_WEEKS}週の動き（{shown}）が"
                f"「{need}後」の前提に合わないため、判定には使いません。",
                "対象外"
            ))

    # ハンマー：小さな実体、長い下ヒゲ、短い上ヒゲ（下落後）
    if body / total < 0.35 and lower >= max(body * 2, total * 0.45) and upper <= total * 0.20:
        add_reversal("ハンマー候補", "下ヒゲが長く、下値で買い戻された形。反転確認が必要。",
                     "強気候補", after_fall(prior), prior)

    # シューティングスター：小さな実体、長い上ヒゲ（上昇後）
    if body / total < 0.35 and upper >= max(body * 2, total * 0.45) and lower <= total * 0.20:
        add_reversal("シューティングスター候補", "上ヒゲが長く、上値で売られた形。",
                     "弱気候補", after_rise(prior), prior)

    # 包み足
    prev_bear = pc < po
    prev_bull = pc > po
    curr_bull = c > o
    curr_bear = c < o
    if prev_bear and curr_bull and o <= pc and c >= po:
        add_reversal("強気の包み足", "今週の陽線実体が前週の陰線実体を包んでいる。",
                     "強気候補", after_fall(prior), prior)
    if prev_bull and curr_bear and o >= pc and c <= po:
        add_reversal("弱気の包み足", "今週の陰線実体が前週の陽線実体を包んでいる。",
                     "弱気候補", after_rise(prior), prior)

    # 三羽烏・三兵（3週連続）。流れそのものを表す形なので前提条件は付けない
    last3 = df.iloc[-3:]
    if len(last3) == 3:
        bearish = all(float(r["Close"]) < float(r["Open"]) for _, r in last3.iterrows())
        bullish = all(float(r["Close"]) > float(r["Open"]) for _, r in last3.iterrows())
        descending = all(float(last3.iloc[i]["Close"]) < float(last3.iloc[i - 1]["Close"]) for i in (1, 2))
        ascending = all(float(last3.iloc[i]["Close"]) > float(last3.iloc[i - 1]["Close"]) for i in (1, 2))
        if bearish and descending:
            results.append(("三羽烏候補", "陰線が3週続き、終値も切り下がっている。", "弱気候補"))
        if bullish and ascending:
            results.append(("赤三兵候補", "陽線が3週続き、終値も切り上がっている。", "強気候補"))

    # 簡易的な宵の明星・明けの明星（3本の位置関係）
    a, b, d = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    ao, ac = float(a["Open"]), float(a["Close"])
    bo, bc = float(b["Open"]), float(b["Close"])
    do, dc = float(d["Open"]), float(d["Close"])
    a_body = abs(ac - ao)
    b_body = abs(bc - bo)
    d_body = abs(dc - do)
    if ac > ao and dc < do and b_body < a_body * 0.55 and b_body < d_body * 0.55 and dc < (ao + ac) / 2:
        add_reversal("宵の明星候補", "上昇後に小さな実体を挟み、強い陰線が出た形。",
                     "弱気候補", after_rise(prior_star), prior_star)
    if ac < ao and dc > do and b_body < a_body * 0.55 and b_body < d_body * 0.55 and dc > (ao + ac) / 2:
        add_reversal("明けの明星候補", "下落後に小さな実体を挟み、強い陽線が出た形。",
                     "強気候補", after_fall(prior_star), prior_star)

    return results


# ============================================================
# チャートパターン候補の簡易検出
# ============================================================

def find_pivots(values, order=3, mode="high"):
    """近傍order本より高い／低い点を抽出する簡易ピボット検出。"""
    arr = np.asarray(values, dtype=float)
    points = []
    for i in range(order, len(arr) - order):
        window = arr[i - order:i + order + 1]
        if mode == "high" and arr[i] == np.max(window):
            points.append((i, arr[i]))
        elif mode == "low" and arr[i] == np.min(window):
            points.append((i, arr[i]))
    return points


def linear_slope(points):
    if len(points) < 2:
        return None
    x = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def detect_chart_patterns(df):
    """
    直近26週を中心に、ピボットの傾き・高安値の収束から候補を出す。
    誤検出を含むため「候補」として扱う。
    """
    results = []
    window = df.tail(26).copy()
    if len(window) < 18:
        return results

    highs = find_pivots(window["High"].values, order=2, mode="high")
    lows = find_pivots(window["Low"].values, order=2, mode="low")

    hs = linear_slope(highs[-4:])
    ls = linear_slope(lows[-4:])

    if hs is not None and ls is not None:
        scale = max(float(window["Close"].mean()), 1)
        # 高値・安値とも上昇
        if hs > scale * 0.0004 and ls > scale * 0.0004:
            if ls > hs * 1.25:
                results.append(("上昇ウェッジ候補", "高値・安値とも上昇し、安値側の上昇が急。"))
            elif hs > ls * 1.25:
                results.append(("上昇チャネル／フラッグ候補", "高値・安値がともに切り上がっている。"))
        # 高値・安値とも下降
        if hs < -scale * 0.0004 and ls < -scale * 0.0004:
            if abs(hs) > abs(ls) * 1.25:
                results.append(("下降ウェッジ候補", "高値側の下落が急で、値幅が収束する可能性。"))
            elif abs(ls) > abs(hs) * 1.25:
                results.append(("下降チャネル／ベアフラッグ候補", "高値・安値がともに切り下がっている。"))

        # 高値切り下げ・安値切り上げ＝対称三角形の候補
        if hs < -scale * 0.0002 and ls > scale * 0.0002:
            results.append(("シンメトリカルトライアングル候補", "高値が切り下がり、安値が切り上がっている。"))
        # 高値ほぼ水平・安値切り上げ
        if abs(hs) <= scale * 0.00025 and ls > scale * 0.0003:
            results.append(("上昇トライアングル候補", "上値がほぼ水平で、安値が切り上がっている。"))
        # 安値ほぼ水平・高値切り下げ
        if abs(ls) <= scale * 0.00025 and hs < -scale * 0.0003:
            results.append(("下降トライアングル候補", "下値がほぼ水平で、戻り高値が切り下がっている。"))

    # ダブルトップ／ボトムの簡易判定
    if len(highs) >= 2:
        p1, p2 = highs[-2], highs[-1]
        gap = abs(p1[1] - p2[1]) / max((p1[1] + p2[1]) / 2, 1)
        if gap < 0.025 and p2[0] - p1[0] >= 3:
            results.append(("ダブルトップ候補", "近い高さの山が2つ確認された。ネックライン割れを要確認。"))

    if len(lows) >= 2:
        p1, p2 = lows[-2], lows[-1]
        gap = abs(p1[1] - p2[1]) / max((p1[1] + p2[1]) / 2, 1)
        if gap < 0.025 and p2[0] - p1[0] >= 3:
            results.append(("ダブルボトム候補", "近い水準の谷が2つ確認された。ネックライン突破を要確認。"))

    if not results:
        results.append(("明確なパターンなし", "直近26週から、設定した条件に合う形状は検出されませんでした。"))

    return results


# ============================================================
# 総合コメント
# ============================================================

def monthly_stats(df, month, ref_date):
    """渡されたデータだけを使い、同じ月の月間騰落率（平均・上昇回数）を集計する。
    週は「その週の金曜日」の属する月に割り当てる。基準日の月は未完了なので除外。"""
    close = df["Close"].astype(float)
    ym = (close.index.normalize() + pd.Timedelta(days=4)).to_period("M")
    last = close.groupby(ym).last()
    ret = (last.pct_change() * 100).iloc[1:]
    ret = ret[ret.index != pd.Period(ref_date, "M")]
    same = ret[ret.index.month == month]
    if len(same) == 0:
        return None
    return {"n": int(len(same)), "mean": float(same.mean()), "wins": int((same > 0).sum())}


def format_stats(stats, month):
    if not stats:
        return "過去の同月データなし"
    return (f"過去{stats['n']}回の{month}月：平均 {stats['mean']:+.2f}%／"
            f"上昇 {stats['wins']}回・下落 {stats['n'] - stats['wins']}回")


def build_analysis(df, market, ref_date=None):
    latest = df.iloc[-1]
    previous = df.iloc[-2]
    # 基準日（ライブ表示は今日、過去検証はその週の金曜日）の月で季節性を引く
    if ref_date is None:
        ref_date = (pd.Timestamp(df.index[-1]).normalize() + pd.Timedelta(days=4)).date()
    month = pd.Timestamp(ref_date).month
    seasonal = SEASONAL_RULES[month] if market["use_calendar"] else None
    stats = monthly_stats(df, month, ref_date)

    close = float(latest["Close"])
    sma5 = latest["SMA5"]
    sma13 = latest["SMA13"]
    sma26 = latest["SMA26"]
    rsi = latest["RSI14"]
    bb_low = latest["BB_LOWER"]
    bb_up = latest["BB_UPPER"]

    candle_patterns = detect_candlestick_patterns(df)
    chart_patterns = detect_chart_patterns(df)

    # トレンド判定
    if pd.notna(sma5) and pd.notna(sma13) and pd.notna(sma26):
        if close > sma5 > sma13 > sma26:
            trend = "上昇トレンド優勢"
            trend_color = "#16803c"
        elif close < sma5 < sma13 < sma26:
            trend = "下降トレンド優勢"
            trend_color = "#c62828"
        elif close < sma26:
            trend = "中期線を下回る調整・下落局面"
            trend_color = "#c07800"
        else:
            trend = "方向感が混在"
            trend_color = "#555555"
    else:
        trend = "データ不足"
        trend_color = "#555555"

    # RSIの説明
    if pd.notna(rsi):
        if rsi >= 70:
            rsi_text = f"RSI {rsi:.1f}：買われすぎ水準"
        elif rsi <= 30:
            rsi_text = f"RSI {rsi:.1f}：売られすぎ水準"
        else:
            rsi_text = f"RSI {rsi:.1f}：中立圏"
    else:
        rsi_text = "RSI：算出中"

    # ボリンジャーバンド位置
    if pd.notna(bb_low) and pd.notna(bb_up):
        if close < float(bb_low):
            bb_text = "終値は−2σを下回る"
        elif close > float(bb_up):
            bb_text = "終値は＋2σを上回る"
        else:
            bb_text = "終値は±2σの範囲内"
    else:
        bb_text = "ボリンジャーバンド：算出中"

    # ---- 総合スコア：項目ごとの点数 × WEIGHTS の合計 ----
    items = []   # (項目名, 点数, 理由)

    def add_item(key, label, points, reason):
        items.append((label, points * WEIGHTS.get(key, 1.0), reason))

    if "上昇トレンド" in trend:
        trend_points = 2
    elif "下降トレンド" in trend:
        trend_points = -2
    elif "下落局面" in trend:
        trend_points = -1
    else:
        trend_points = 0
    add_item("trend", "トレンド", trend_points, trend)

    if pd.notna(rsi):
        add_item("rsi", "RSI", 1 if rsi <= 30 else -1 if rsi >= 70 else 0, rsi_text)
    if pd.notna(bb_low) and pd.notna(bb_up):
        add_item("bb", "ボリンジャー",
                 1 if close < float(bb_low) else -1 if close > float(bb_up) else 0, bb_text)

    bull_names = [n for n, _, k in candle_patterns if k == "強気候補"]
    bear_names = [n for n, _, k in candle_patterns if k == "弱気候補"]
    add_item("candle", "ローソク足", max(-2, min(2, len(bull_names) - len(bear_names))),
             "、".join(bull_names + bear_names) or "該当なし")

    chart_points = sum(CHART_PATTERN_POINTS.get(n, 0) for n, _ in chart_patterns)
    add_item("chart", "チャート形状", max(-2, min(2, chart_points)),
             "、".join(n for n, _ in chart_patterns))

    if seasonal:
        add_item("season", "季節性", {"買え": 1, "売れ": -1}.get(seasonal["signal"], 0),
                 f"{month}月：{seasonal['signal']}")

    score = float(sum(p for _, p, _ in items))
    if score >= 2:
        overall, overall_color = "強気優勢", "#16803c"
    elif score >= 0.5:
        overall, overall_color = "やや強気", "#3f8f4f"
    elif score <= -2:
        overall, overall_color = "弱気優勢", "#c62828"
    elif score <= -0.5:
        overall, overall_color = "やや弱気", "#c8602a"
    else:
        overall, overall_color = "拮抗", "#555555"

    return {
        "latest_date": df.index[-1].strftime("%Y-%m-%d"),
        "close": close,
        "change": close - float(previous["Close"]),
        "change_pct": (close / float(previous["Close"]) - 1) * 100,
        "seasonal": seasonal,
        "month": month,
        "stats": stats,
        "trend": trend,
        "trend_color": trend_color,
        "rsi_text": rsi_text,
        "bb_text": bb_text,
        "candle_patterns": candle_patterns,
        "chart_patterns": chart_patterns,
        "overall": overall,
        "score": score,
        "score_items": items,
        "overall_color": overall_color,
        "sma5": float(sma5) if pd.notna(sma5) else None,
        "sma13": float(sma13) if pd.notna(sma13) else None,
        "sma26": float(sma26) if pd.notna(sma26) else None,
    }


# ============================================================
# バックテスト
# ============================================================

def format_score_items(items):
    return "\n".join(f"・{label} {points:+g}　{reason}" for label, points, reason in items)


def run_backtest(df, market):
    """各週について「その週までのデータだけ」で判定を作り、その後の騰落を記録する。"""
    close = df["Close"].astype(float).values
    records = []
    for i in range(30, len(df)):
        prefix = df.iloc[:i + 1]
        ref = (df.index[i].normalize() + pd.Timedelta(days=4)).date()
        rep_ = build_analysis(prefix, market, ref_date=ref)
        fwd = {}
        for hz in BACKTEST_HORIZONS:
            fwd[hz] = (close[i + hz] / close[i] - 1) * 100 if i + hz < len(df) else None
        records.append({
            "date": df.index[i],
            "overall": rep_["overall"],
            "score": rep_["score"],
            "season": rep_["seasonal"]["signal"] if rep_["seasonal"] else None,
            "candles": [n for n, _, k in rep_["candle_patterns"] if k != "対象外"],
            "charts": [n for n, _ in rep_["chart_patterns"] if n != "明確なパターンなし"],
            "fwd": fwd,
        })
    return records


def summarize_group(records):
    out = {"n": len(records)}
    for hz in BACKTEST_HORIZONS:
        vals = [r["fwd"][hz] for r in records if r["fwd"][hz] is not None]
        out[hz] = (len(vals), float(np.mean(vals)), float(np.mean([v > 0 for v in vals])) * 100) if vals else None
    return out


def build_backtest_table(records):
    rows = [("基準", "全週（比較用）", summarize_group(records))]
    for label in OVERALL_ORDER:
        rows.append(("総合評価", label, summarize_group([r for r in records if r["overall"] == label])))
    if any(r["season"] for r in records):
        for sig in ("買え", "待て", "売れ"):
            rows.append(("季節性", f"{sig}の月", summarize_group([r for r in records if r["season"] == sig])))
    for field, section in (("candles", "ローソク足"), ("charts", "チャート形状")):
        counts = {}
        for r in records:
            for name in r[field]:
                counts[name] = counts.get(name, 0) + 1
        for name in sorted(counts, key=lambda n: -counts[n]):
            rows.append((section, name, summarize_group([r for r in records if name in r[field]])))
    return rows


def score_correlation(records):
    corr = {}
    for hz in BACKTEST_HORIZONS:
        pairs = [(r["score"], r["fwd"][hz]) for r in records if r["fwd"][hz] is not None]
        if len(pairs) > 10:
            arr = np.array(pairs, dtype=float)
            if arr[:, 0].std() > 0 and arr[:, 1].std() > 0:
                corr[hz] = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
    return corr


def compute_backtest(df, market):
    records = run_backtest(df, market)
    return {
        "rows": build_backtest_table(records),
        "corr": score_correlation(records),
        "n": len(records),
        "first": records[0]["date"].strftime("%Y-%m-%d"),
        "last": records[-1]["date"].strftime("%Y-%m-%d"),
    }


