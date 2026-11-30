"""Do the models beat random entries that trade as often? A model that merely trades less also pays fewer fees.

    python freqtrade_lab/random_control.py            # runs, resuming; then --report
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from freqtrade_lab import run  # noqa: E402

CSV = run.RESULTS / "freqtrade_random.csv"
RATES = (0.01, 0.03, 0.08, 0.3)
SEEDS = (0, 1)
FIELDS = ["rate", "seed", "side", "period", "status", "trades", "profit_pct", "error"]


def one(job):
    rate, seed, side, period = job
    row = dict(rate=rate, seed=seed, side=side, period=period, status="error", error="")
    with tempfile.TemporaryDirectory(prefix="ftrandom-") as tmp:
        tmp = Path(tmp)
        for sub in ("results", "userdir/strategies", "userdir/logs"):
            (tmp / sub).mkdir(parents=True)
        (tmp / "config.json").write_text(json.dumps(run.config("Control (no model)", "random")))
        cmd = [run.FREQTRADE, "backtesting", "--config", str(tmp / "config.json"), "--userdir", str(tmp / "userdir"), "--datadir", run.DATA,
               "--strategy", "RandomDirection", "--strategy-path", str(run.LAB / "strategies"), "--timeframe", "1h", "--timeframe-detail", "1m",
               "--timerange", run.PERIODS[period], "--fee", str(run.FEE), "--cache", "none", "--export", "trades",
               "--backtest-directory", str(tmp / "results")]
        env = dict(os.environ, NAIVE_DIR=side, RANDOM_RATE=str(rate), RANDOM_SEED=str(seed))
        out = subprocess.run(cmd, capture_output=True, text=True, env=env)
        archives = sorted((tmp / "results").glob("*.zip"))
        if out.returncode == 0 and archives:
            with zipfile.ZipFile(archives[-1]) as z:
                name = next(n for n in z.namelist() if n.endswith(".json") and "_config" not in n)
                s = json.loads(z.read(name))["strategy"]["RandomDirection"]
            row.update(status="ok", trades=s["total_trades"], profit_pct=round(100 * s["profit_total"], 2))
        else:
            lines = [l for l in (out.stdout + out.stderr).splitlines() if "ERROR" in l or "Error" in l]
            row["error"] = (lines[-1] if lines else f"exit {out.returncode}")[-200:]
    return row


def at_trades(points, trades):
    """Random result for this many trades, by linear interpolation between the random runs (clamped at both ends)."""
    pts = sorted(points)
    if trades <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if trades <= x1:
            return y0 + (y1 - y0) * (trades - x0) / (x1 - x0)
    return pts[-1][1]


def report():
    from quant import report as out
    from freqtrade_lab import report as main_report
    random_rows = [r for r in csv.DictReader(CSV.open()) if r["status"] == "ok"]
    curve = {}
    for side in ("long", "short"):
        for period in run.PERIODS:
            pts = []
            for rate in RATES:
                g = [r for r in random_rows if r["side"] == side and r["period"] == period and float(r["rate"]) == rate]
                if g:
                    pts.append((mean(int(r["trades"]) for r in g), mean(float(r["profit_pct"]) for r in g)))
            curve[side, period] = pts
    rows = []
    runs = [r for r in main_report.load("detail1m") if r["model"] != "Control (no model)"]
    for side in ("long", "short"):
        for model in [m for m in run.MODELS if run.MODELS[m]]:
            g = [r for r in runs if r["model"] == model and r["side"] == side and curve[side, r["period"]]]
            if len(g) != len(run.PERIODS):
                continue
            gaps = [float(r["profit_pct"]) - at_trades(curve[side, r["period"]], int(r["trades"])) for r in g]
            rows.append((model, side, f"{mean(float(r['profit_pct']) for r in g):+.1f}%",
                         f"{mean(float(r['profit_pct']) - x for r, x in zip(g, gaps)):+.1f}%", f"{mean(gaps):+.1f}",
                         f"{sum(x > 0 for x in gaps)} of {len(gaps)}"))
    low = min(int(r["trades"]) for r in random_rows)
    high = max(int(r["trades"]) for r in random_rows)
    out.write("random_control", f"""
Random entries with the same exits, costs, months and 1-minute fills: {len(random_rows)} runs ({len(RATES)} entry rates, {len(SEEDS)} seeds),
from {low} to {high} trades per month. For each model and month, "random at the same activity" is read off these runs at the model's number
of trades.

{out.table(["Model", "Side", "Model, mean per month", "Random at the same activity", "Gap (points)", "Months better than random"], rows)}

Two seeds and 8 months are few: a gap of a few points with 4 to 6 months better is what chance alone can produce.
""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    if not ap.parse_args().report:
        done = [r for r in csv.DictReader(CSV.open()) if r["status"] == "ok"] if CSV.exists() else []
        seen = {(float(r["rate"]), int(r["seed"]), r["side"], r["period"]) for r in done}
        jobs = [(a, s, side, p) for p in run.PERIODS for side in ("long", "short") for a in RATES for s in SEEDS if (a, s, side, p) not in seen]
        with CSV.open("w", newline="") as f, ThreadPoolExecutor(3) as pool:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(done)
            for row in pool.map(one, jobs):
                w.writerow(row)
                f.flush()
                print(*row.values(), flush=True)
    report()
