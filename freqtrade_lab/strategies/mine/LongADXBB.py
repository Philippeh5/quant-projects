"""Long mean-reversion strategy validated for dry-run (1x, 1h, 14 futures pairs).

Causal signals only:
  - Cluc/BinH style dip below Bollinger bands with EMA50 and volume filters;
  - ADX(14) > 25 confirms sufficient directional movement.
Exit on a return to the Bollinger mid line, plus ROI/stop/trailing.

Validated on 8 monthly periods: +2.31%/month average, 6/8 positive,
max drawdown 5.58%, Sharpe 3.67, ~41 trades/month.
"""
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy


class LongADXBB(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '1h'
    startup_candle_count = 260
    process_only_new_candles = False

    minimal_roi = {"0": 0.018}
    stoploss = -0.05
    trailing_stop = True
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.012
    trailing_only_offset_is_reached = True

    can_short = False
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: str | None, side: str, **kwargs) -> float:
        """Always trade at 1x: leverage is deliberately disabled."""
        return 1.0

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        bb20 = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe['bb_lower'] = bb20['lower']
        dataframe['bb_mid'] = bb20['mid']
        bb40 = qtpylib.bollinger_bands(dataframe['close'], window=40, stds=2)
        dataframe['lower40'] = bb40['lower']
        dataframe['bbdelta'] = (bb40['mid'] - bb40['lower']).abs()
        dataframe['closedelta'] = (dataframe['close'] - dataframe['close'].shift(1)).abs()
        dataframe['tail'] = (dataframe['close'] - dataframe['low']).abs()
        dataframe['ema50'] = ta.EMA(dataframe, timeperiod=50)
        dataframe['volmean30'] = dataframe['volume'].rolling(30).mean()
        dataframe['adx14'] = ta.ADX(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cluc = (
            (dataframe['close'] < dataframe['ema50'])
            & (dataframe['close'] < 0.98 * dataframe['bb_lower'])
            & (dataframe['volume'] < dataframe['volmean30'].shift(1) * 20)
            & (dataframe['volume'] > 0)
            & (dataframe['adx14'] > 25)
        )
        binhv = (
            (dataframe['lower40'].shift(1) > 0)
            & (dataframe['bbdelta'] > dataframe['close'] * 0.008)
            & (dataframe['closedelta'] > dataframe['close'] * 0.0175)
            & (dataframe['tail'] < dataframe['bbdelta'] * 0.25)
            & (dataframe['close'] < dataframe['lower40'].shift(1))
            & (dataframe['close'] <= dataframe['close'].shift(1))
            & (dataframe['adx14'] > 25)
        )
        dataframe.loc[cluc | binhv, 'enter_long'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe['close'] > dataframe['bb_mid'], 'exit_long'] = 1
        return dataframe
