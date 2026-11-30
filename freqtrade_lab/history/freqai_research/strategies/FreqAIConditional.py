"""FreqAI trained only on the candles where the causal Bollinger/ADX core fires."""
import os

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy


class FreqAIConditional(IStrategy):
    """Predict the rebound of a mean-reversion signal; filter the same signal."""

    INTERFACE_VERSION = 3
    timeframe = '1h'
    startup_candle_count = 100
    process_only_new_candles = False

    filter_threshold = float(os.environ.get('FREQAI_FILTER', '0.003'))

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

    def _base_features(self, df: DataFrame) -> DataFrame:
        bb = qtpylib.bollinger_bands(qtpylib.typical_price(df), window=20, stds=2)
        df['bb_lower'] = bb['lower']
        df['bb_mid'] = bb['mid']
        bb40 = qtpylib.bollinger_bands(df['close'], window=40, stds=2)
        df['lower40'] = bb40['lower']
        df['bbdelta'] = (bb40['mid'] - bb40['lower']).abs()
        df['closedelta'] = (df['close'] - df['close'].shift(1)).abs()
        df['tail'] = (df['close'] - df['low']).abs()
        df['ema50'] = ta.EMA(df, timeperiod=50)
        df['volmean30'] = df['volume'].rolling(30).mean()
        df['adx14'] = ta.ADX(df)
        return df

    def _signal(self, df: DataFrame) -> pd.Series:
        cluc = (
            (df['close'] < df['ema50'])
            & (df['close'] < 0.985 * df['bb_lower'])
            & (df['volume'] < df['volmean30'].shift(1) * 20)
            & (df['volume'] > 0)
            & (df['adx14'] > 25)
        )
        binhv = (
            (df['lower40'].shift(1) > 0)
            & (df['bbdelta'] > df['close'] * 0.008)
            & (df['closedelta'] > df['close'] * 0.0175)
            & (df['tail'] < df['bbdelta'] * 0.25)
            & (df['close'] < df['lower40'].shift(1))
            & (df['close'] <= df['close'].shift(1))
            & (df['adx14'] > 25)
        )
        return cluc | binhv

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        dataframe = self._base_features(dataframe)
        dataframe[f'%-signal_close_bb_lower-{period}'] = (
            dataframe['close'] / dataframe['bb_lower'] - 1
        )
        dataframe[f'%-signal_adx-{period}'] = dataframe['adx14']
        dataframe[f'%-signal_vol-{period}'] = (
            dataframe['volume'] / dataframe['volume'].rolling(period).mean() - 1
        )
        dataframe[f'%-signal_ema_dist-{period}'] = (
            dataframe['close'] / dataframe['ema50'] - 1
        )
        dataframe[f'%-signal_bb_width-{period}'] = (
            dataframe['bbdelta'] / dataframe['close']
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
        df = self._base_features(dataframe.copy())
        sig = self._signal(df).to_numpy()
        close = df['close'].to_numpy()
        mid = df['bb_mid'].to_numpy()
        target = np.full(len(df), np.nan)
        for i in range(len(df) - 1):
            if not sig[i]:
                continue
            for j in range(i + 1, min(i + 25, len(df))):
                if close[j] > mid[j]:
                    target[i] = close[j] / close[i] - 1
                    break
        dataframe['&tgt'] = target
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)
        if '&tgt' not in dataframe:
            dataframe['&tgt'] = np.nan
        if 'do_predict' not in dataframe:
            dataframe['do_predict'] = 0
        dataframe['&tgt'] = dataframe['&tgt'].fillna(-1.0)
        return self._base_features(dataframe)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        ml = (dataframe['do_predict'] == 1) & (dataframe['&tgt'] > self.filter_threshold)
        dataframe.loc[self._signal(dataframe) & ml, 'enter_long'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe['close'] > dataframe['bb_mid'], 'exit_long'] = 1
        return dataframe
