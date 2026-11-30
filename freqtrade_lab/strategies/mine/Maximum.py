# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these imports ---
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

# --------------------------------
import talib.abstract as ta
import pandas_ta as pta
from technical import qtpylib
import logging

logger = logging.getLogger(__name__)


class Maximum(IStrategy):
    INTERFACE_VERSION = 3

    # On reste sur 15m
    timeframe_opt = CategoricalParameter(["5m", "15m"], default="15m", space="buy", optimize=True)
    timeframe = timeframe_opt.value

    can_short_opt = BooleanParameter(default=True, space="buy", optimize=True)
    can_short: bool = can_short_opt.value

    # === ROI : On vise des mouvements moyens ===
    minimal_roi_0 = DecimalParameter(0.02, 0.10, default=0.06, decimals=2, space="buy", optimize=True)
    minimal_roi_40 = DecimalParameter(0.01, 0.05, default=0.03, decimals=2, space="buy", optimize=True)
    minimal_roi_80 = DecimalParameter(0.005, 0.02, default=0.01, decimals=2, space="buy", optimize=True)
    
    @property
    def minimal_roi(self):
        return {
            "0": float(self.minimal_roi_0.value),
            "40": float(self.minimal_roi_40.value), 
            "80": float(self.minimal_roi_80.value),
        }

    @minimal_roi.setter
    def minimal_roi(self, value):
        pass

    # Pont pour la compatibilité (Correction du bug précédent)
    def min_roi_reached_entry(self, trade: Trade, trade_dur: int, current_time: datetime) -> Tuple[Optional[float], Optional[float]]:
        roi_list = [x for x in self.minimal_roi.keys() if int(x) <= trade_dur]
        if not roi_list:
            return None, None
        roi_entry = max(roi_list, key=lambda x: int(x))
        return float(roi_entry), self.minimal_roi[roi_entry]

    # === STOPLOSS : COMPROMIS V5/V6 ===
    # -5% : Assez large pour respirer, assez serré pour ne pas mourir.
    stoploss_opt = DecimalParameter(-0.08, -0.03, default=-0.05, decimals=2, space="sell", optimize=True)
    
    @property
    def stoploss(self):
        return float(self.stoploss_opt.value)

    @stoploss.setter
    def stoploss(self, value):
        pass

    # === TRAILING STOP ===
    trailing_stop = True
    trailing_stop_positive = 0.01 # On sécurise dès 1% de gain
    trailing_stop_positive_offset = 0.02 # On laisse 1% de mou
    trailing_only_offset_is_reached = True

    process_only_new_candles = True
    startup_candle_count_calculate = IntParameter(100, 300, default=200, space="buy")
    
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.startup_candle_count = self.startup_candle_count_calculate.value

    # === PARAMETRES INDICATEURS ===
    buy_adx_strong = IntParameter(25, 45, default=25, space="buy", optimize=True)
    sell_adx_strong = IntParameter(25, 45, default=25, space="sell", optimize=True)
    
    # On demande PLUS de confirmations pour réduire le nombre de trades
    condition_minimum_long = IntParameter(2, 5, default=3, space="buy", optimize=True)
    condition_minimum_short = IntParameter(2, 5, default=3, space="sell", optimize=True)

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False
    }

    @property
    def plot_config(self):
        return {
            "main_plot": {
                "supertrend": {"color": "green"},
                "ema200": {"color": "black"},
            },
            "subplots": {
                "MACD": {
                    "macd": {"color": "blue"},
                    "macdsignal": {"color": "orange"},
                },
                "RSI": {
                    "rsi": {"color": "red"},
                }
            }
        }

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
            proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
            side: str, **kwargs) -> float:
        return 2.0 

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 1. Momentum
        dataframe['rsi'] = ta.RSI(dataframe)
        dataframe['adx'] = ta.ADX(dataframe)
        
        # 2. Moyennes Mobiles
        dataframe["ema5"] = ta.EMA(dataframe, timeperiod=5)
        dataframe["ema20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["ema200"] = ta.EMA(dataframe, timeperiod=200)
        
        # 3. MACD
        macd = ta.MACD(dataframe)
        dataframe["macd"] = macd['macd']
        dataframe["macdsignal"] = macd['macdsignal']
        
        # 4. Bollinger Bands & WIDTH
        bollinger = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe["bb_upperband"] = bollinger["upper"]
        dataframe["bb_lowerband"] = bollinger["lower"]
        dataframe["bb_width"] = (dataframe["bb_upperband"] - dataframe["bb_lowerband"]) / bollinger["mid"]

        # 5. Volume Flow
        # Moyenne des volumes pour filtrer les périodes creuses
        dataframe['volume_mean_slow'] = dataframe['volume'].rolling(window=30).mean()
        
        # CMF
        mfm = ((dataframe['close'] - dataframe['low']) - (dataframe['high'] - dataframe['close'])) / (dataframe['high'] - dataframe['low'])
        mfm = mfm.replace([np.inf, -np.inf], 0)
        mfv = mfm * dataframe['volume']
        dataframe['cmf'] = mfv.rolling(window=20).sum() / dataframe['volume'].rolling(window=20).sum()

        # 6. EWO (Elliott Wave Oscillator) - Nouveau filtre puissant
        # EWO = SMA(5) - SMA(35)
        dataframe['ewo'] = ta.EMA(dataframe, timeperiod=5) - ta.EMA(dataframe, timeperiod=35)

        # 7. Fisher RSI
        rsi_fisher = 0.1 * (dataframe["rsi"] - 50)
        dataframe["fisher_rsi"] = (np.exp(2 * rsi_fisher) - 1) / (np.exp(2 * rsi_fisher) + 1)

        # 8. Supertrend
        dataframe = self.supertrend(dataframe, atr_period=10, multiplier=3.0)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['enter_long'] = 0
        dataframe['enter_short'] = 0
        dataframe['enter_tag'] = ''

        # =========================
        #      LONG STRATEGY
        # =========================
        
        trigger_long_conditions = {
            # Supertrend Flip
            "Trig_Supertrend_Flip": (
                (dataframe["supertrend_direction"] == 1) &
                (dataframe["supertrend_direction"].shift(1) == -1)
            ),
            # MACD Cross Low
            "Trig_MACD_Cross_Low": (
                (dataframe["macd"] > dataframe["macdsignal"]) &
                (dataframe["macd"].shift(1) < dataframe["macdsignal"].shift(1)) &
                (dataframe["macd"] < 0) 
            ),
            # EWO Cross (Pulse) - Nouveau
            "Trig_EWO_Pulse": (
                (dataframe["ewo"] > 0) &
                (dataframe["ewo"].shift(1) <= 0)
            )
        }

        confirm_long_conditions = {
            "Conf_Trend_ADX": (dataframe['adx'] > self.buy_adx_strong.value),
            "Conf_Trend_Master": (dataframe['close'] > dataframe['ema200']),
            # FILTRE VOLUME : Obligatoire pour éviter les faux signaux
            "Conf_Vol_Strong": (dataframe['volume'] > dataframe['volume_mean_slow']), 
            "Conf_CMF_Pos": (dataframe['cmf'] > -0.05),
            "Conf_RSI_Safe": (dataframe['rsi'] < 65),
            "Conf_Volatility_OK": (dataframe['bb_width'] > 0.015) 
        }

        long_conf_count = pd.Series(0, index=dataframe.index)
        for name, condition in confirm_long_conditions.items():
            long_conf_count += condition.astype(int)

        for name, trigger in trigger_long_conditions.items():
            min_req = self.condition_minimum_long.value
            entry_signal = trigger & (long_conf_count >= min_req)
            
            if entry_signal.any():
                dataframe.loc[entry_signal, 'enter_long'] = 1
                dataframe.loc[entry_signal, 'enter_tag'] += f"{name}|"

        # =========================
        #      SHORT STRATEGY
        # =========================
        if self.can_short:
            trigger_short_conditions = {
                "Trig_Supertrend_Flip_Bear": (
                    (dataframe["supertrend_direction"] == -1) &
                    (dataframe["supertrend_direction"].shift(1) == 1)
                ),
                "Trig_MACD_Cross_High": (
                    (dataframe["macd"] < dataframe["macdsignal"]) &
                    (dataframe["macd"].shift(1) > dataframe["macdsignal"].shift(1)) &
                    (dataframe["macd"] > 0) 
                ),
                "Trig_EWO_Pulse_Bear": (
                    (dataframe["ewo"] < 0) &
                    (dataframe["ewo"].shift(1) >= 0)
                )
            }

            confirm_short_conditions = {
                "Conf_Trend_ADX": (dataframe['adx'] > self.sell_adx_strong.value),
                "Conf_Trend_Master": (dataframe['close'] < dataframe['ema200']),
                "Conf_Vol_Strong": (dataframe['volume'] > dataframe['volume_mean_slow']),
                "Conf_CMF_Neg": (dataframe['cmf'] < 0.05),
                "Conf_RSI_Safe": (dataframe['rsi'] > 35),
                "Conf_Volatility_OK": (dataframe['bb_width'] > 0.015)
            }

            short_conf_count = pd.Series(0, index=dataframe.index)
            for name, condition in confirm_short_conditions.items():
                short_conf_count += condition.astype(int)

            for name, trigger in trigger_short_conditions.items():
                min_req = self.condition_minimum_short.value
                entry_signal = trigger & (short_conf_count >= min_req)
                
                if entry_signal.any():
                    dataframe.loc[entry_signal, 'enter_short'] = 1
                    dataframe.loc[entry_signal, 'enter_tag'] += f"{name}|"

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        dataframe['exit_tag'] = ''

        # --- Sorties LONG ---
        # Retour à la sortie "Patience" (Supertrend) qui a fait ses preuves en V4
        cond_long_st_exit = (dataframe['supertrend_direction'] == -1) & (dataframe['supertrend_direction'].shift(1) == 1)
        # Sniper Exit (RSI extreme)
        cond_long_rsi_exit = (dataframe['rsi'] > 80) & (dataframe['rsi'] < dataframe['rsi'].shift(1))
        
        dataframe.loc[cond_long_st_exit, 'exit_long'] = 1
        dataframe.loc[cond_long_st_exit, 'exit_tag'] += "Exit_ST_Flip|"
        dataframe.loc[cond_long_rsi_exit, 'exit_long'] = 1
        dataframe.loc[cond_long_rsi_exit, 'exit_tag'] += "Exit_RSI_Peak|"

        # --- Sorties SHORT ---
        if self.can_short:
            cond_short_st_exit = (dataframe['supertrend_direction'] == 1) & (dataframe['supertrend_direction'].shift(1) == -1)
            cond_short_rsi_exit = (dataframe['rsi'] < 20) & (dataframe['rsi'] > dataframe['rsi'].shift(1))
            
            dataframe.loc[cond_short_st_exit, 'exit_short'] = 1
            dataframe.loc[cond_short_st_exit, 'exit_tag'] += "Exit_ST_Flip|"
            dataframe.loc[cond_short_rsi_exit, 'exit_short'] = 1
            dataframe.loc[cond_short_rsi_exit, 'exit_tag'] += "Exit_RSI_Peak|"

        return dataframe

    def supertrend(self, dataframe: DataFrame, atr_period: int = 10, multiplier: float = 3.0) -> DataFrame:
        st = pta.supertrend(dataframe['high'], dataframe['low'], dataframe['close'], length=atr_period, multiplier=multiplier)
        cols = st.columns
        st_val = cols[0]
        st_dir = cols[1]
        st_df = pd.DataFrame(index=dataframe.index)
        st_df['supertrend'] = st[st_val]
        st_df['supertrend_direction'] = st[st_dir].astype(int)
        st_df['in_uptrend'] = st_df['supertrend_direction'] == 1
        dataframe = pd.concat([dataframe, st_df], axis=1)
        return dataframe