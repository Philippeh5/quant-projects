# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file

import logging
from functools import reduce
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Any, Union

import talib.abstract as ta
import pandas_ta as pta
import pandas as pd
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy, CategoricalParameter, DecimalParameter, IntParameter
from freqtrade.strategy import merge_informative_pair, stoploss_from_open, stoploss_from_absolute, informative

logger = logging.getLogger(__name__)

class FreqaiStrategy(IStrategy):
    """
    Stratégie FreqAI V3 "Golden" (Optimisée par Hyperopt - +31% / Drawdown 3%)
    """
    INTERFACE_VERSION = 3

    timeframe = '5m' 

    # === PARAMETRES HYPEROPT (Gagnants - Ne pas toucher !) ===
    
    # ROI : Stratégie "Swing" Agressive
    # On vise +22% ! On accepte de sortir à +7% après 24min.
    minimal_roi = {
        "0": 0.228,
        "24": 0.074,
        "60": 0.014,
        "127": 0
    }

    # Stoploss Large pour encaisser la volatilité
    stoploss = -0.179

    # Trailing Stop : On laisse courir les gains
    trailing_stop = True
    trailing_stop_positive = 0.062  # Active le trailing à +6.2%
    trailing_stop_positive_offset = 0.095 # Suit à distance de 3.3% (9.5 - 6.2)
    trailing_only_offset_is_reached = False

    can_short = True

    # === SEUILS D'ENTRÉE OPTIMISÉS ===
    # L'IA est devenue très exigeante : elle ne trade que les signaux très forts.
    buy_signal_threshold = DecimalParameter(0.001, 0.015, default=0.014, space='buy', optimize=True)
    sell_signal_threshold = DecimalParameter(-0.015, -0.001, default=-0.015, space='sell', optimize=True)
    
    # Filtres RSI
    buy_rsi_max = IntParameter(50, 80, default=76, space='buy', optimize=True)
    sell_rsi_min = IntParameter(20, 50, default=24, space='sell', optimize=True)

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int, metadata: Dict, **kwargs):
        # Indicateurs pour nourrir l'IA
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["mfi"] = ta.MFI(dataframe, timeperiod=period)
        dataframe["adx"] = ta.ADX(dataframe, timeperiod=period)

        bollinger = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=period, stds=2.2)
        dataframe["bb_width"] = (bollinger["upper"] - bollinger["lower"]) / bollinger["mid"]
        
        dataframe["ema"] = ta.EMA(dataframe, timeperiod=period)
        dataframe["ema_dist"] = (dataframe["close"] - dataframe["ema"]) / dataframe["close"]

        dataframe["volume_mean"] = dataframe["volume"].rolling(window=period).mean()
        dataframe["rel_volume"] = dataframe["volume"] / dataframe["volume_mean"]

        return dataframe

    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: Dict, **kwargs):
        # Données temporelles et Heikin Ashi
        dataframe["date"] = pd.to_datetime(dataframe["date"])
        dataframe["hour"] = dataframe["date"].dt.hour
        dataframe["dayofweek"] = dataframe["date"].dt.dayofweek
        
        ha = pta.ha(dataframe['open'], dataframe['high'], dataframe['low'], dataframe['close'])
        dataframe["ha_open"] = ha["HA_open"]
        dataframe["ha_close"] = ha["HA_close"]
        dataframe["ha_trend"] = (dataframe["ha_close"] - dataframe["ha_open"]) / dataframe["ha_open"]
        
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: Dict, **kwargs):
        dataframe["%-raw_close"] = dataframe["close"]
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: Dict, **kwargs):
        # Cible : Rendement moyen futur
        dataframe["&s_close_mean"] = (
            dataframe["close"]
            .shift(-self.freqai_info["feature_parameters"]["label_period_candles"])
            .rolling(self.freqai_info["feature_parameters"]["label_period_candles"])
            .mean()
            / dataframe["close"]
            - 1
        )
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: Dict) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)
        # Recalcul du RSI pour le filtre manuel
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: Dict) -> DataFrame:
        
        if '&s_close_mean' in dataframe.columns and 'do_predict' in dataframe.columns:
            
            # --- CONDITIONS LONG ---
            dataframe.loc[
                (
                    # IA très sélective (> 1.4% de hausse prédite)
                    (dataframe["&s_close_mean"] > self.buy_signal_threshold.value) &
                    (dataframe["volume"] > 0) &
                    (dataframe['do_predict'] == 1) &
                    (dataframe['rsi'] < self.buy_rsi_max.value) 
                ),
                'enter_long'] = 1

            # --- CONDITIONS SHORT ---
            if self.can_short:
                dataframe.loc[
                    (
                        # IA très sélective (< -1.5% de baisse prédite)
                        (dataframe["&s_close_mean"] < self.sell_signal_threshold.value) &
                        (dataframe["volume"] > 0) &
                        (dataframe['do_predict'] == 1) &
                        (dataframe['rsi'] > self.sell_rsi_min.value)
                    ),
                    'enter_short'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: Dict) -> DataFrame:
        # On interdit à la stratégie de sortir manuellement.
        # Seuls le ROI, le Trailing Stop et le Stoploss (calculés par Hyperopt) gèrent la sortie.
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        return dataframe