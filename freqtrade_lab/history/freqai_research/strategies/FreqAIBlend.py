"""Hybrid strategy: proven Bollinger/ADX signal filtered by a FreqAI prediction."""
import os

import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy


class FreqAIBlend(IStrategy):
    """FreqAI filters the causal mean-reversion core instead of trading alone."""

    INTERFACE_VERSION = 3
    timeframe = '1h'
    startup_candle_count = 100
    process_only_new_candles = False

    filter_threshold = float(os.environ.get('FREQAI_FILTER', '0.0'))
    filter_lt = os.environ.get('FREQAI_FILTER_LT', '0') == '1'
    use_di_filter = os.environ.get('FREQAI_DI', '') != ''
    di_max = float(os.environ.get('FREQAI_DI', '1.0'))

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
        if '&tgt' not in dataframe:
            dataframe['&tgt'] = 0.0
        if 'do_predict' not in dataframe:
            dataframe['do_predict'] = 0
        dataframe['&tgt'] = dataframe['&tgt'].fillna(0.0)

        bb = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe['bb_lower'] = bb['lower']
        dataframe['bb_mid'] = bb['mid']
        bb40 = qtpylib.bollinger_bands(dataframe['close'], window=40, stds=2)
        dataframe['lower40'] = bb40['lower']
        dataframe['bbdelta'] = (bb40['mid'] - bb40['lower']).abs()
        dataframe['closedelta'] = (dataframe['close'] - dataframe['close'].shift(1)).abs()
        dataframe['tail'] = (dataframe['close'] - dataframe['low']).abs()
        dataframe['ema50'] = ta.EMA(dataframe, timeperiod=50)
        dataframe['volmean30'] = dataframe['volume'].rolling(30).mean()
        dataframe['adx14'] = ta.ADX(dataframe)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cluc = (
            (dataframe['close'] < dataframe['ema50'])
            & (dataframe['close'] < 0.985 * dataframe['bb_lower'])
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
        pred_ok = (
            (dataframe['&tgt'] < self.filter_threshold) if self.filter_lt
            else (dataframe['&tgt'] > self.filter_threshold)
        )
        ml = (dataframe['do_predict'] == 1) & pred_ok
        if self.use_di_filter and 'DI_values' in dataframe:
            ml &= dataframe['DI_values'] < self.di_max
        dataframe.loc[(cluc | binhv) & ml, 'enter_long'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe['close'] > dataframe['bb_mid'], 'exit_long'] = 1
        return dataframe
