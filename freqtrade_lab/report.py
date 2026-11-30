"""Summary of the FreqAI runs, written to results/freqtrade.md.

    python -m freqtrade_lab.report
"""
import csv
from statistics import mean

from quant import report

MONTHS = 8


def load(label):
    path = report.RESULTS / f"freqtrade_{label}.csv"
    return [r for r in csv.DictReader(path.open()) if r["status"] == "ok"] if path.exists() else []


def summary(rows):
    """{(model, side): figures}, only for combinations where every month ran."""
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["side"]), {})[r["period"]] = r
    out = {}
    for key, months in groups.items():
        if len(months) != MONTHS:
            continue
        p = [float(r["profit_pct"]) for r in months.values()]
        out[key] = dict(mean=mean(p), worst=min(p), positive=sum(x > 0 for x in p),
                        drawdown=max(float(r["drawdown_pct"]) for r in months.values()),
                        trades=mean(int(r["trades"]) for r in months.values()), months={m: float(r["profit_pct"]) for m, r in months.items()})
    return out


def beats_control(model, control):
    """Months where the model did better than the no-model control on the same side."""
    return sum(model["months"][m] > control["months"][m] for m in model["months"])


def main():
    fine, coarse = summary(load("detail1m")), summary(load("coarse"))
    control = "Control (no model)"
    rows = []
    for (model, side), s in sorted(fine.items(), key=lambda kv: (kv[0][1], -kv[1]["mean"])):
        c = coarse.get((model, side))
        vs = "—" if model == control else f"{beats_control(s, fine[(control, side)])} of {MONTHS}"
        rows.append((model, side, f"{s['mean']:+.1f}%", f"{c['mean']:+.1f}%" if c else "—", f"{s['positive']} of {MONTHS}",
                     vs, f"{s['worst']:+.1f}%", f"{s['drawdown']:.0f}%", f"{s['trades']:.0f}"))
    headers = ["Model", "Side", "Mean per month (1m fills)", "Same runs, 1h fills", "Positive months",
               "Months above control", "Worst month", "Worst drawdown", "Trades per month"]
    report.write("freqtrade", f"""
Binance USDⓈ-M futures, 14 pairs, 1h signals, 8 separate months, 90 days of training before each month, 0.1% cost per side.
Same exits for every row (take profit 2%, stop 5%, trailing 0.5% after 1.2%). {len(load('detail1m'))} runs with 1-minute fill detail, {len(load('coarse'))} without.
Funding fees as available in the local data. Each month starts from the same wallet; the mean is not a compounded return.

{report.table(headers, rows)}
""")


if __name__ == "__main__":
    main()
