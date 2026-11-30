import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from pandas import DataFrame
from typing import Dict, Optional, Union, Tuple
from functools import reduce
from freqtrade.exchange import Exchange 

from freqtrade.strategy import (
    IStrategy,
    Trade,
    Order,
    PairLocks,
    informative,
    BooleanParameter,
    CategoricalParameter,
    DecimalParameter,
    IntParameter,
    RealParameter,
    timeframe_to_minutes,
    timeframe_to_next_date,
    timeframe_to_prev_date,
    merge_informative_pair,
    stoploss_from_absolute,
    stoploss_from_open,
)

import talib.abstract as ta
import pandas_ta as pta
from technical import qtpylib
import logging

logger = logging.getLogger(__name__)

class Strategyn03(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "3m"
    can_short: bool = True

    minimal_roi = {
        "0": 0.057,
        "12": 0.03,
        "33": 0.009,
        "90": 0
    }

    stoploss_opt = DecimalParameter(-0.10, -0.02, default=-0.08, decimals=3, space="stoploss", optimize=True)
    stoploss = stoploss_opt.value
    startup_candle_count_calculate = IntParameter(1, 50, default=22, space="buy")

    bullish_percentage = DecimalParameter(0.01, 0.10, default=0.05, space="buy")
    bearish_percentage = DecimalParameter(0.01, 0.10, default=0.05, space="sell")

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.startup_candle_count = self.startup_candle_count_calculate.value

    trailing_stop = True
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.01
    trailing_only_offset_is_reached = True

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = True
    ignore_roi_if_entry_signal = True

    def bot_loop_start(self, **kwargs) -> None:
        if not hasattr(self, 'exchange') or self.exchange is None:
            self.exchange = self.dp._exchange
            logger.info(f"Exchange initialized: {self.exchange}")

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Calcul du pourcentage de variation
        dataframe['price_change'] = dataframe['close'].pct_change() * 100

        # Convertir en float, gérer les valeurs non numériques
        dataframe['price_change'] = dataframe['price_change'].apply(lambda x: float(x) if isinstance(x, (int, float)) else np.nan)

        # Seuil de détection pour les tendances
        threshold = 2.0

        # Calcul des signaux
        dataframe['signal'] = dataframe['price_change'].apply(lambda x: x if isinstance(x, (float, int)) else np.nan)
        dataframe['bullish'] = (dataframe['signal'] > threshold)
        dataframe['bearish'] = (dataframe['signal'] < -threshold)

        # Détection des fins de tendance haussière et baissière
        dataframe['bullish_end'] = (dataframe['bullish'] & ~dataframe['bullish'].shift(-1).fillna(False))
        dataframe['bearish_end'] = (dataframe['bearish'] & ~dataframe['bearish'].shift(-1).fillna(False))

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Acheter (Long) à la fin d'une tendance baissière confirmée
        dataframe.loc[
            dataframe['bearish_end'],
            'buy'
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Vendre (Short) à la fin d'une tendance haussière confirmée
        dataframe.loc[
            dataframe['bullish_end'],
            'sell'
        ] = 1
        return dataframe

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            entry_tag: Optional[str], side: str, **kwargs) -> float:
        total_capital = self.wallets.get_total_stake_amount()
        stake_amount = total_capital * 0.20
        return stake_amount

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        return 10.0

    def informative_pairs(self):
        return []
