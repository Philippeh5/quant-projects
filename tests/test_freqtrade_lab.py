import importlib.util
import subprocess
from pathlib import Path

import pytest

from freqtrade_lab import report, run

PY = Path(run.FREQTRADE).parent / "python"
STRATEGIES = Path(run.__file__).parent / "strategies"

CAUSAL = """
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from FreqAIResearch import FreqAIResearch as S
n = 600; r = np.random.default_rng(0); c = 100 * np.exp(np.cumsum(r.normal(0, .01, n)))
d = pd.DataFrame({'date': pd.date_range('2026-01-01', periods=n, freq='h', tz='UTC'), 'open': c, 'high': c * 1.01,
                  'low': c * .99, 'close': c, 'volume': r.uniform(1, 9, n)})
s = S.__new__(S)
def features(x):
    x = s.feature_engineering_expand_all(x.copy(), 14, {})
    return s.feature_engineering_standard(x, {}).filter(like='%-')
changed = d.copy(); changed.loc[400:, ['open', 'high', 'low', 'close', 'volume']] *= 3
a, b = features(d), features(changed)
assert len(a.columns) > 8
pd.testing.assert_frame_equal(a.iloc[:400], b.iloc[:400])
print('causal')
"""


@pytest.mark.skipif(not PY.exists(), reason="freqtrade not installed")
def test_features_never_use_future_candles():
    out = subprocess.run([str(PY), "-c", CAUSAL, str(STRATEGIES)], capture_output=True, text=True)
    assert "causal" in out.stdout, out.stderr[-1500:]


def test_configs_hold_no_credentials():
    for model in run.MODELS:
        cfg = run.config(model, "t")
        assert cfg["dry_run"] is True and cfg["exchange"]["key"] == "" and cfg["exchange"]["secret"] == ""
        assert "telegram" not in cfg and "api_server" not in cfg


def test_summary_drops_incomplete_combinations():
    rows = [dict(model="m", side="long", period=str(i), profit_pct="1", drawdown_pct="2", trades="3") for i in range(8)]
    assert report.summary(rows)[("m", "long")]["mean"] == 1
    assert report.summary(rows[:7]) == {}
