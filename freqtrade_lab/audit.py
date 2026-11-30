"""Audit of every strategy in strategies/mine: look-ahead bias first, then the same 8 months with honest fills.

    python freqtrade_lab/audit.py          # resumes where it stopped; then: python freqtrade_lab/audit.py --report
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from freqtrade_lab import run  # noqa: E402

MINE = run.LAB / "strategies" / "mine"
CSV = run.RESULTS / "audit_runs.csv"
BIAS = run.RESULTS / "audit_lookahead.csv"
BIAS_RANGE = "20260701-20261031"
FIELDS = ["strategy", "period", "status", "timeframe", "trades", "profit_pct", "winrate_pct", "drawdown_pct", "error"]


def names():
    return sorted(p.stem for p in MINE.glob("*.py"))


def timeframe(name):
    found = re.search(r"""^\s+timeframe\s*=\s*['"](\w+)['"]""", (MINE / f"{name}.py").read_text(), re.M)
    return found.group(1) if found else "5m"


def negative_shifts(name):
    """Lines that read a future candle (shift with a negative number)."""
    lines = (MINE / f"{name}.py").read_text().splitlines()
    return [i for i, l in enumerate(lines, 1) if re.search(r"shift\(\s*(periods\s*=\s*)?-\s*\d", l.split("#")[0])]


def command(tmp, verb, name, period):
    for sub in ("results", "userdir/strategies", "userdir/logs"):
        (tmp / sub).mkdir(parents=True, exist_ok=True)
    (tmp / "config.json").write_text(json.dumps(run.config("Control (no model)", "audit")))
    return [run.FREQTRADE, verb, "--config", str(tmp / "config.json"), "--userdir", str(tmp / "userdir"), "--datadir", run.DATA,
            "--strategy", name, "--strategy-path", str(MINE), "--timerange", run.PERIODS[period], "--fee", str(run.FEE)]


def backtest(job):
    name, period = job
    tf = timeframe(name)
    row = dict(strategy=name, period=period, status="error", timeframe=tf, error="")
    with tempfile.TemporaryDirectory(prefix="ftaudit-") as tmp:
        tmp = Path(tmp)
        cmd = command(tmp, "backtesting", name, period) + ["--cache", "none", "--export", "trades",
                                                           "--backtest-directory", str(tmp / "results")]
        if tf != "1m":
            cmd += ["--timeframe-detail", "1m"]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            row["error"] = "timeout after 15 minutes"
            return row
        archives = sorted((tmp / "results").glob("*.zip"))
        if out.returncode == 0 and archives:
            with zipfile.ZipFile(archives[-1]) as z:
                member = next(n for n in z.namelist() if n.endswith(".json") and "_config" not in n and f"_{name}" not in n)
                s = json.loads(z.read(member))["strategy"][name]
            row.update(status="ok", trades=s["total_trades"], profit_pct=round(100 * s["profit_total"], 2),
                       winrate_pct=round(100 * s.get("winrate", 0), 1),
                       drawdown_pct=round(100 * s.get("max_drawdown_account", 0), 1))
        else:
            lines = [l for l in (out.stdout + out.stderr).splitlines() if "ERROR" in l or "Error" in l]
            row["error"] = (lines[-1] if lines else f"exit {out.returncode}")[-200:]
    return row


def lookahead(name):
    with tempfile.TemporaryDirectory(prefix="ftbias-") as tmp:
        tmp = Path(tmp)
        export = tmp / "bias.csv"
        cmd = command(tmp, "lookahead-analysis", name, "2026-10") + ["--lookahead-analysis-exportfilename", str(export),
                                                                     "--minimum-trade-amount", "5"]
        cmd[cmd.index("--timerange") + 1] = BIAS_RANGE  # a longer window, so that slow strategies trade enough
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            return dict(strategy=name, verdict="not finished", detail="timeout")
        if export.exists():
            row = next((r for r in csv.DictReader(export.open()) if r.get("strategy") == name), None)
            if row:
                biased = str(row.get("has_bias")).strip().lower() in ("true", "yes", "1")
                return dict(strategy=name, verdict="biased" if biased else "no bias found",
                            detail=(row.get("biased_indicators") or "")[:120])
    return dict(strategy=name, verdict="not conclusive", detail="no result (often: too few trades)")


def report():
    from quant import report as out
    bias = {r["strategy"]: r for r in csv.DictReader(BIAS.open())}
    runs = list(csv.DictReader(CSV.open()))
    rows = []
    for name in names():
        ok = [r for r in runs if r["strategy"] == name and r["status"] == "ok"]
        shifts = negative_shifts(name)
        verdict = bias.get(name, {}).get("verdict", "not run")
        if len(ok) == len(run.PERIODS):
            p = [float(r["profit_pct"]) for r in ok]
            figures = (f"{mean(p):+.1f}%", f"{sum(x > 0 for x in p)} of {len(p)}", f"{min(p):+.1f}%",
                       f"{mean(int(r['trades']) for r in ok):.0f}")
            key = mean(p)
        else:
            figures, key = (f"did not run ({len(ok)} of {len(run.PERIODS)})", "—", "—", "—"), -1e9
        flagged = verdict == "biased" or bool(shifts)
        rows.append((flagged, -key, (name, timeframe(name), verdict,
                                     ", ".join(map(str, shifts)) or "—", *figures)))
    headers = ["Strategy", "Candles", "lookahead-analysis", "Lines with a negative shift", "Mean per month", "Positive months",
               "Worst month", "Trades per month"]
    ordered = sorted(rows, key=lambda x: x[:2])
    ran = lambda r: not r[4].startswith("did not run")
    suspect = [r for f, _, r in ordered if f]
    clean = [r for f, _, r in ordered if not f and r[2] == "no bias found" and ran(r)]
    unsure = [r for f, _, r in ordered if not f and r not in clean]
    why = {}
    for r in runs:
        if r["status"] != "ok":
            why[r["strategy"]] = r["error"].split(" - ERROR - ")[-1]
    failures = out.table(["Strategy", "Why it did not run"], [(n, why[n]) for n in sorted(why)])
    out.write("audit", f"""
lookahead-analysis runs on October 2026, or on July to October when a strategy trades too little for one month. Same 14 pairs and 8 months as the model comparison, futures, 0.1% cost per side, 1-minute fill detail (1-minute strategies have none finer).

**Automated check passed, no negative shift found**

{out.table(headers, clean)}

**Not established: the automated check could not decide, or the strategy did not run**

{out.table(headers, unsure)}

**Suspect: reads future candles somewhere. Their figures must not be taken as performance**

{out.table(headers, suspect)}

**Errors**

{failures}

A negative shift is harmless in a training label, and a clean automated check does not prove a strategy is free of bias.
""")


def append(path, fields, rows):
    done = list(csv.DictReader(path.open())) if path.exists() else []
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(done)
        for row in rows:
            w.writerow(row)
            f.flush()
            print(*row.values(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not args.report:
        run.RESULTS.mkdir(exist_ok=True)
        seen = {r["strategy"] for r in csv.DictReader(BIAS.open())} if BIAS.exists() else set()
        with ThreadPoolExecutor(args.workers) as pool:
            append(BIAS, ["strategy", "verdict", "detail"], pool.map(lookahead, [n for n in names() if n not in seen]))
            done = {(r["strategy"], r["period"]) for r in csv.DictReader(CSV.open())} if CSV.exists() else set()
            append(CSV, FIELDS, pool.map(backtest, [(n, p) for n in names() for p in run.PERIODS if (n, p) not in done]))
    report()
