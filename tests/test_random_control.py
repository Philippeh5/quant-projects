from freqtrade_lab import random_control as r


def test_reads_random_result_at_the_models_activity():
    points = [(300, -9.0), (100, -3.0), (200, -5.0)]
    assert r.at_trades(points, 150) == -4.0
    assert r.at_trades(points, 50) == -3.0 and r.at_trades(points, 900) == -9.0
