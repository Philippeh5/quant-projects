"""MeanReversionADXBoth — signaux long et short causaux dans une seule stratégie."""

import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy


class MeanReversionADXBoth(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '5m'

    minimal_roi = {"0": 0.018}
    stoploss = -0.05
    trailing_stop = True
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.012
    trailing_only_offset_is_reached = True

    can_short = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    startup_candle_count = 260
    process_only_new_candles = False

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        bb20 = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe['bb_lower'] = bb20['lower']
        dataframe['bb_mid'] = bb20['mid']
        dataframe['bb_upper'] = bb20['upper']

        bb40 = qtpylib.bollinger_bands(dataframe['close'], window=40, stds=2)
        dataframe['lower40'] = bb40['lower']
        dataframe['upper40'] = bb40['upper']
        dataframe['bbdelta'] = (bb40['mid'] - bb40['lower']).abs()
        dataframe['closedelta'] = (dataframe['close'] - dataframe['close'].shift(1)).abs()
        dataframe['tail'] = (dataframe['close'] - dataframe['low']).abs()
        dataframe['tail_up'] = (dataframe['high'] - dataframe['close']).abs()

        dataframe['ema50'] = ta.EMA(dataframe, timeperiod=50)
        dataframe['volmean30'] = dataframe['volume'].rolling(30).mean()
        dataframe['adx14'] = ta.ADX(dataframe)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cluc_long = (
            (dataframe['close'] < dataframe['ema50'])
            & (dataframe['close'] < 0.985 * dataframe['bb_lower'])
            & (dataframe['volume'] < dataframe['volmean30'].shift(1) * 20)
            & (dataframe['volume'] > 0)
            & (dataframe['adx14'] > 25)
        )
        binhv_long = (
            (dataframe['lower40'].shift(1) > 0)
            & (dataframe['bbdelta'] > dataframe['close'] * 0.008)
            & (dataframe['closedelta'] > dataframe['close'] * 0.0175)
            & (dataframe['tail'] < dataframe['bbdelta'] * 0.25)
            & (dataframe['close'] < dataframe['lower40'].shift(1))
            & (dataframe['close'] <= dataframe['close'].shift(1))
            & (dataframe['adx14'] > 25)
        )
        cluc_short = (
            (dataframe['close'] > dataframe['ema50'])
            & (dataframe['close'] > 1.015 * dataframe['bb_upper'])
            & (dataframe['volume'] < dataframe['volmean30'].shift(1) * 20)
            & (dataframe['volume'] > 0)
            & (dataframe['adx14'] > 25)
        )
        binhv_short = (
            (dataframe['upper40'].shift(1) > 0)
            & (dataframe['bbdelta'] > dataframe['close'] * 0.008)
            & (dataframe['closedelta'] > dataframe['close'] * 0.0175)
            & (dataframe['tail_up'] < dataframe['bbdelta'] * 0.25)
            & (dataframe['close'] > dataframe['upper40'].shift(1))
            & (dataframe['close'] >= dataframe['close'].shift(1))
            & (dataframe['adx14'] > 25)
        )
        dataframe.loc[cluc_long | binhv_long, 'enter_long'] = 1
        dataframe.loc[cluc_short | binhv_short, 'enter_short'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe['close'] > dataframe['bb_mid'], 'exit_long'] = 1
        dataframe.loc[dataframe['close'] < dataframe['bb_mid'], 'exit_short'] = 1
        return dataframe
