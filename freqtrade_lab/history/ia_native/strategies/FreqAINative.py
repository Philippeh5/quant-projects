"""AI-native FreqAI strategy: entries and exits are driven by the model itself.

No Bollinger/ADX entry signal is used. Features are strictly causal; labels are
truncated by FreqAI at each backtest window (see freqai-running.md).
"""
import os

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy


class FreqAINative(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '1h'
    startup_candle_count = 200
    process_only_new_candles = False

    mode = os.environ.get('FREQAI_MODE', 'both')
    label_type = os.environ.get('FREQAI_LABEL_TYPE', 'clf')
    prob_threshold = float(os.environ.get('FREQAI_PROB', '0.60'))
    reg_threshold = float(os.environ.get('FREQAI_REG', '0.002'))
    label_threshold = float(os.environ.get('FREQAI_LABEL_THR', '0.0'))
    exit_mode = os.environ.get('FREQAI_EXIT_MODE', 'flip')

    minimal_roi = {"0": 0.02}
    stoploss = -0.05
    trailing_stop = True
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.012
    trailing_only_offset_is_reached = True

    can_short = mode in ('short', 'both')
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        dataframe[f'%-rsi-{period}'] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f'%-adx-{period}'] = ta.ADX(dataframe, timeperiod=period)
        dataframe[f'%-mfi-{period}'] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f'%-ret1-{period}'] = dataframe['close'] / dataframe['close'].shift(1) - 1
        dataframe[f'%-ret3-{period}'] = dataframe['close'] / dataframe['close'].shift(3) - 1
        dataframe[f'%-ret6-{period}'] = dataframe['close'] / dataframe['close'].shift(6) - 1
        dataframe[f'%-ema_dist-{period}'] = (
            dataframe['close'] / ta.EMA(dataframe, timeperiod=period) - 1
        )
        bb = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=period, stds=2)
        dataframe[f'%-bb_width-{period}'] = (bb['upper'] - bb['lower']) / bb['mid']
        dataframe[f'%-bb_pos-{period}'] = dataframe['close'] / bb['lower'] - 1
        dataframe[f'%-rel_volume-{period}'] = (
            dataframe['volume'] / dataframe['volume'].rolling(period).mean() - 1
        )
        dataframe[f'%-candle_range-{period}'] = (
            (dataframe['high'] - dataframe['low']) / dataframe['close']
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
        fwd = dataframe['close'].shift(-n).rolling(n).mean() / dataframe['close'] - 1
        if self.label_type in ('reg', 'regmt'):
            dataframe['&tgt'] = fwd
            if self.label_type == 'regmt':
                dataframe['&tgt2'] = fwd.abs()
        else:
            dataframe['&-dir'] = np.where(fwd > self.label_threshold, 'up', 'down')
            if self.label_type == 'multi':
                dataframe['&-mag'] = np.where(fwd.abs() > 0.005, 'big', 'small')
        return dataframe

    def _prediction_ok(self, dataframe: DataFrame) -> DataFrame:
        return dataframe['do_predict'] == 1

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)
        if 'do_predict' not in dataframe:
            dataframe['do_predict'] = 0
        if self.label_type not in ('reg', 'regmt'):
            for c in ['up', 'down']:
                if c not in dataframe:
                    dataframe[c] = 0.5
                dataframe[c] = dataframe[c].fillna(0.5)
        else:
            if '&tgt' not in dataframe:
                dataframe['&tgt'] = 0.0
            dataframe['&tgt'] = dataframe['&tgt'].fillna(0.0)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        ok = self._prediction_ok(dataframe) & (dataframe['volume'] > 0)
        if self.label_type not in ('reg', 'regmt'):
            long_sig = dataframe['up'] > self.prob_threshold
            short_sig = dataframe['down'] > self.prob_threshold
        else:
            long_sig = dataframe['&tgt'] > self.reg_threshold
            short_sig = dataframe['&tgt'] < -self.reg_threshold
        if self.mode in ('long', 'both'):
            dataframe.loc[ok & long_sig, 'enter_long'] = 1
        if self.mode in ('short', 'both'):
            dataframe.loc[ok & short_sig, 'enter_short'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.exit_mode == 'none':
            return dataframe
        if self.label_type not in ('reg', 'regmt'):
            dataframe.loc[dataframe['down'] > 0.5, 'exit_long'] = 1
            dataframe.loc[dataframe['up'] > 0.5, 'exit_short'] = 1
        else:
            dataframe.loc[dataframe['&tgt'] < 0, 'exit_long'] = 1
            dataframe.loc[dataframe['&tgt'] > 0, 'exit_short'] = 1
        return dataframe
