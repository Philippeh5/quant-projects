"""FreqAI mean-reversion experiment (causal features, monthly retraining)."""
import os

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy


class FreqAIMeanRev(IStrategy):
    """LightGBM predicts the next-hour return; entry only on strong positive predictions."""

    INTERFACE_VERSION = 3
    timeframe = '5m'
    startup_candle_count = 100
    process_only_new_candles = False

    # Overridable via env vars for screening; hard-coded in the final version.
    buy_threshold = float(os.environ.get('FREQAI_BUY_THRESH', '0.003'))
    sell_threshold = float(os.environ.get('FREQAI_SELL_THRESH', '-0.001'))

    minimal_roi = {"0": 0.015}
    stoploss = -0.05
    trailing_stop = True
    trailing_stop_positive = 0.004
    trailing_stop_positive_offset = 0.010
    trailing_only_offset_is_reached = True
    can_short = os.environ.get('FREQAI_SHORT', '0') == '1'
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        dataframe[f'%-rsi-{period}'] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f'%-adx-{period}'] = ta.ADX(dataframe, timeperiod=period)
        dataframe[f'%-mfi-{period}'] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f'%-ema_dist-{period}'] = (
            (dataframe['close'] - ta.EMA(dataframe, timeperiod=period)) / dataframe['close']
        )
        bb = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=period, stds=2)
        dataframe[f'%-bb_width-{period}'] = (bb['upper'] - bb['lower']) / bb['mid']
        dataframe[f'%-close_bb_lower-{period}'] = dataframe['close'] / bb['lower'] - 1
        dataframe[f'%-rel_volume-{period}'] = (
            dataframe['volume'] / dataframe['volume'].rolling(period).mean() - 1
        )
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame,
                                     metadata: dict, **kwargs) -> DataFrame:
        dt = pd.to_datetime(dataframe['date'], utc=True)
        dataframe['%-hour'] = (dt.dt.hour + 1) / 25
        dataframe['%-dow'] = (dt.dt.dayofweek + 1) / 7
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame,
                           metadata: dict, **kwargs) -> DataFrame:
        n = self.freqai_info['feature_parameters']['label_period_candles']
        dataframe['&tgt'] = dataframe['close'].shift(-n).rolling(n).mean() / dataframe['close'] - 1
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)
        # Fallback for missing predictions, so the model never trades blind.
        if '&tgt' not in dataframe:
            dataframe['&tgt'] = 0.0
        if 'do_predict' not in dataframe:
            dataframe['do_predict'] = 0
        dataframe['&tgt'] = dataframe['&tgt'].fillna(0.0)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        valid = (dataframe['do_predict'] == 1) & (dataframe['volume'] > 0)
        dataframe.loc[valid & (dataframe['&tgt'] > self.buy_threshold), 'enter_long'] = 1
        if self.can_short:
            dataframe.loc[valid & (dataframe['&tgt'] < -self.buy_threshold), 'enter_short'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe['&tgt'] < self.sell_threshold, 'exit_long'] = 1
        if self.can_short:
            dataframe.loc[dataframe['&tgt'] > -self.sell_threshold, 'exit_short'] = 1
        return dataframe
