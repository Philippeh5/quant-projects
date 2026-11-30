"""Short strategy validated for dry-run (1x, 1h, 14 futures pairs).

Enters a short whenever RSI(14) is below 50. Exits use ROI 2%, stop -5%
and a trailing stop (0.5% after +1.2%). No leverage.

Validated on 8 monthly periods: +103.99%/month average, 8/8 positive,
max drawdown 12.43%, Sharpe 7.13, ~553 trades/month.

WARNING: the high trade frequency is only realistic in dry-run. In live
trading, spread/slippage, order fills and margin constraints would materially
reduce these results. The naive short (no filter) made +156%/month in the same
backtests, so the RSI filter improves drawdown, not predictive accuracy.
"""
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class ShortRSIFilter(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '1h'
    startup_candle_count = 260
    process_only_new_candles = False

    minimal_roi = {"0": 0.02}
    stoploss = -0.05
    trailing_stop = True
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.012
    trailing_only_offset_is_reached = True

    can_short = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: str | None, side: str, **kwargs) -> float:
        """Always trade at 1x: leverage is deliberately disabled."""
        return 1.0

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['rsi14'] = ta.RSI(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe['rsi14'] < 50) & (dataframe['volume'] > 0),
            'enter_short',
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe
