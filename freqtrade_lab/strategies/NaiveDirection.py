"""Control: no model at all. Enter on every candle in one direction, with exactly the same exits."""
import os

from pandas import DataFrame
from freqtrade.strategy import IStrategy


class NaiveDirection(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '1h'
    startup_candle_count = 50
    process_only_new_candles = False

    direction = os.environ.get('NAIVE_DIR', 'short')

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

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.direction == 'long':
            dataframe.loc[dataframe['volume'] > 0, 'enter_long'] = 1
        else:
            dataframe.loc[dataframe['volume'] > 0, 'enter_short'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe
