"""Walk-forward comparison of FreqAI models against a no-model control, with 1-minute fill detail.

    python freqtrade_lab/run.py            # needs freqtrade installed; resumes where it stopped
    python freqtrade_lab/run.py --detail none --label coarse   # the same runs filled on 1h candles only

Candle data is read from $FREQTRADE_DATA (see README.md to download it). Nothing here places a real order.
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent
RESULTS = LAB.parent / "results"
FREQTRADE = os.environ.get("FREQTRADE_BIN", str(Path.home() / "Projets/freqtrade/.venv/bin/freqtrade"))
DATA = os.environ.get("FREQTRADE_DATA", str(Path.home() / "Projets/freqtrade/user_data/data/binanceusdm"))
PAIRS = [f"{c}/USDT:USDT" for c in ("AAVE", "ANKR", "CHZ", "COTI", "GRT", "JASMY", "LTC", "NEAR", "RENDER", "RUNE",
                                    "TAO", "THETA", "TRX", "VET")]
PERIODS = {"2025-11": "20251101-20251201", "2026-01": "20260101-20260201", "2026-02": "20260201-20260301",
           "2026-04": "20260401-20260501", "2026-06": "20260601-20260701", "2026-07": "20260701-20260801",
           "2026-09": "20260901-20261001", "2026-10": "20261001-20261031"}
MODELS = {"Control (no model)": None, "LightGBMClassifier": "clf", "XGBoostClassifier": "clf",
          "ForestClassifier": "clf", "LightGBMRegressor": "reg", "XGBoostRegressor": "reg"}
SIDES = ("long", "short")
FEE = 0.001  # per side, slippage included
FIELDS = ["model", "side", "period", "status", "trades", "profit_pct", "winrate_pct", "drawdown_pct", "seconds", "error"]


def params(model):
    if model.startswith("LightGBM"):
        return {"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 60, "n_jobs": 1,
                "verbosity": -1, "random_state": 42}
    if model.startswith("XGBoost"):
        return {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 4, "n_jobs": 1, "tree_method": "hist",
                "random_state": 42}
    return {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 20, "n_jobs": 1, "random_state": 42}


def config(model, identifier):
    cfg = {
        "max_open_trades": 5, "stake_currency": "USDT", "stake_amount": "unlimited", "tradable_balance_ratio": 0.99,
        "dry_run": True, "dry_run_wallet": 50, "trading_mode": "futures", "margin_mode": "isolated", "timeframe": "1h",
        "entry_pricing": {"price_side": "same", "use_order_book": True, "order_book_top": 1},
        "exit_pricing": {"price_side": "same", "use_order_book": True, "order_book_top": 1},
        "exchange": {"name": "binanceusdm", "key": "", "secret": "", "pair_whitelist": PAIRS, "pair_blacklist": []},
        "pairlists": [{"method": "StaticPairList"}],
    }
    if MODELS[model]:
        cfg["freqai"] = {
            "enabled": True, "identifier": identifier, "purge_old_models": 2, "train_period_days": 90,
            "backtest_period_days": 30,
            "feature_parameters": {"include_timeframes": ["1h"], "include_corr_pairlist": [], "label_period_candles": 6,
                                   "include_shifted_candles": 1, "weight_factor": 0.5, "DI_threshold": 0.8,
                                   "indicator_periods_candles": [10, 20]},
            "data_split_parameters": {"test_size": 0.2, "random_state": 42, "shuffle": False},
            "model_training_parameters": params(model),
        }
    return cfg


def one(job, detail):
    model, side, period = job
    row = dict(model=model, side=side, period=period, status="error", error="")
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="ftlab-") as tmp:  # fresh models every run: nothing is reused
        tmp = Path(tmp)
        for sub in ("results", "userdir/models", "userdir/strategies", "userdir/logs"):
            (tmp / sub).mkdir(parents=True)
        (tmp / "config.json").write_text(json.dumps(config(model, "lab")))
        cmd = [FREQTRADE, "backtesting", "--config", str(tmp / "config.json"), "--userdir", str(tmp / "userdir"),
               "--datadir", DATA, "--strategy-path", str(LAB / "strategies"), "--timeframe", "1h",
               "--timerange", PERIODS[period], "--fee", str(FEE), "--cache", "none", "--export", "trades",
               "--backtest-directory", str(tmp / "results")]
        if detail != "none":
            cmd += ["--timeframe-detail", detail]
        if MODELS[model]:
            cmd += ["--strategy", "FreqAIResearch", "--freqaimodel", model]
            if model == "ForestClassifier":
                cmd += ["--freqaimodel-path", str(LAB / "models")]
        else:
            cmd += ["--strategy", "NaiveDirection"]
        env = dict(os.environ, FREQAI_MODE=side, NAIVE_DIR=side, FREQAI_LABEL_TYPE=MODELS[model] or "",
                   FREQAI_PROB="0.65", FREQAI_REG="0.005", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        out = subprocess.run(cmd, capture_output=True, text=True, env=env)
        archives = sorted((tmp / "results").glob("*.zip"))
        if out.returncode == 0 and archives:
            with zipfile.ZipFile(archives[-1]) as z:
                name = next(n for n in z.namelist() if n.endswith(".json") and "_config" not in n)
                s = next(iter(json.loads(z.read(name))["strategy"].values()))
            row.update(status="ok", trades=s["total_trades"], profit_pct=round(100 * s["profit_total"], 2),
                       winrate_pct=round(100 * s.get("winrate", 0), 1),
                       drawdown_pct=round(100 * s.get("max_drawdown_account", 0), 1))
        else:
            lines = [l for l in (out.stdout + out.stderr).splitlines() if "ERROR" in l or "Error" in l]
            row["error"] = (lines[-1] if lines else f"exit {out.returncode}")[-250:]
    row["seconds"] = int(time.time() - started)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", default="1m")
    ap.add_argument("--label", default="detail1m")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", help="model|side|period, to try a single run")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"freqtrade_{args.label}.csv"
    done = []
    if path.exists():
        done = [r for r in csv.DictReader(path.open()) if r["status"] == "ok"]
    seen = {(r["model"], r["side"], r["period"]) for r in done}
    jobs = [(m, s, p) for p in PERIODS for s in SIDES for m in MODELS if (m, s, p) not in seen]
    if args.only:
        jobs = [tuple(args.only.split("|"))]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(done)
        with ThreadPoolExecutor(args.workers) as pool:
            for row in pool.map(lambda j: one(j, args.detail), jobs):
                writer.writerow(row)
                f.flush()
                print(row["model"], row["side"], row["period"], row["status"], row.get("profit_pct", row["error"]),
                      f"{row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
