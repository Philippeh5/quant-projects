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
    informative,  # @informative decorator
    # Hyperopt Parameters
    BooleanParameter,
    CategoricalParameter,
    DecimalParameter,
    IntParameter,
    RealParameter,
    # timeframe helpers
    timeframe_to_minutes,
    timeframe_to_next_date,
    timeframe_to_prev_date,
    # Strategy helper functions
    merge_informative_pair,
    stoploss_from_absolute,
    stoploss_from_open,
)

# --------------------------------
# Add your lib to import here
import talib.abstract as ta
import pandas_ta as pta
from technical import qtpylib
import logging

logger = logging.getLogger(__name__)


class ScalpingStrategy(IStrategy):
    """
    Stratégie de scalping optimisée pour le timeframe 1 minute.
    Utilise des indicateurs réactifs et légers pour minimiser la latence.
    
    Indicateurs clés:
    - EMA courts (3, 8, 13)
    - RSI (période courte)
    - Stochastic Oscillator
    - Bollinger Bands
    - MACD
    - VWAP
    - ATR
    - Supertrend
    """
    # Strategy interface version - allow new iterations of the strategy interface.
    # Check the documentation or the Sample strategy to get the latest version.
    INTERFACE_VERSION = 3

    # Optimal timeframe for the strategy.
    timeframe = "1m"
    
    # Minimal ROI designed for the strategy.
    # This attribute will be overridden if the config file contains "minimal_roi".
    minimal_roi_0 = DecimalParameter(0.01, 0.05, default=0.02, decimals=3, space="roi", optimize=True)
    minimal_roi_10 = DecimalParameter(0.005, 0.02, default=0.01, decimals=3, space="roi", optimize=True)
    minimal_roi_20 = DecimalParameter(0.0, 0.01, default=0.005, decimals=3, space="roi", optimize=True)
    
    minimal_roi = {
        "0": minimal_roi_0.value,
        "10": minimal_roi_10.value,
        "20": minimal_roi_20.value
        }

    # Optimal stoploss designed for the strategy.
    # This attribute will be overridden if the config file contains "stoploss".
    stoploss_opt = DecimalParameter(-0.01, -0.8, default=-0.03, decimals=3, space="stoploss", optimize=True)
    stoploss = stoploss_opt.value
    startup_candle_count_calculate = IntParameter(1, 30, default=20, space="buy")
    
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.startup_candle_count = self.startup_candle_count_calculate.value
        # Fix trailing stop parameters
        self.trailing_stop = self.trailing_stop_opt.value
        self.trailing_stop_positive = self.trailing_stop_positive.value
        self.trailing_stop_positive_offset = self.trailing_stop_positive_offset.value

    # Trailing stoploss
    trailing_stop_opt = BooleanParameter(default=True, space="stoploss", optimize=True)
    trailing_stop = trailing_stop_opt.value
    trailing_stop_positive = DecimalParameter(0.001, 0.01, default=0.005, decimals=3, space="stoploss", optimize=True)
    trailing_stop_positive_offset = DecimalParameter(0.002, 0.02, default=0.01, decimals=3, space="stoploss", optimize=True)
    trailing_only_offset_is_reached = True  # N'active qu'une fois l'offset atteint

    # Exit condition parameters
    sell_condition_minimum_long = IntParameter(1, 3, default=2, space="sell", optimize=True)
    sell_condition_minimum_short = IntParameter(1, 3, default=2, space="sell", optimize=True)

    # Short trading parameters
    short_rsi_upper = IntParameter(70, 90, default=80, space="buy", optimize=True)
    short_stoch_upper = IntParameter(70, 90, default=80, space="buy", optimize=True)
    short_bb_upper = DecimalParameter(0.5, 1.0, default=0.8, decimals=2, space="buy", optimize=True)
    short_macd_signal = BooleanParameter(default=True, space="buy", optimize=True)
    short_vwap_below = BooleanParameter(default=True, space="buy", optimize=True)
    short_atr_multiplier = DecimalParameter(0.5, 2.0, default=1.0, decimals=1, space="buy", optimize=True)

    # Run "populate_indicators()" only for new candle.
    process_only_new_candles_opt = BooleanParameter(default=True, space="buy", optimize=True)
    process_only_new_candles = process_only_new_candles_opt.value

    # These values can be overridden in the config.
    use_exit_signal_opt = BooleanParameter(default=True, space="sell", optimize=True)
    use_exit_signal = use_exit_signal_opt.value
    exit_profit_only_opt = BooleanParameter(default=True, space="sell", optimize=True)
    exit_profit_only = exit_profit_only_opt.value
    ignore_roi_if_entry_signal_opt = BooleanParameter(default=True, space="buy", optimize=True)
    ignore_roi_if_entry_signal = ignore_roi_if_entry_signal_opt.value

    # Strategy parameters
    buy_rsi = IntParameter(10, 30, default=22, space="buy", optimize=True)
    sell_rsi = IntParameter(70, 90, default=78, space="sell", optimize=True)

    # Separate condition minimums for long and short
    condition_minimum_long = IntParameter(4, 10, default=6, space="buy", optimize=True)
    condition_minimum_short = IntParameter(3, 8, default=5, space="buy", optimize=True)
    required_minimum_long = IntParameter(2, 4, default=2, space="buy", optimize=True)
    required_minimum_short = IntParameter(4, 6, default=4, space="buy", optimize=True)
    
    # Stochastic parameters
    stoch_k = IntParameter(3, 5, default=3, space="buy", optimize=True)
    stoch_d = IntParameter(2, 3, default=2, space="buy", optimize=True)
    stoch_upper = IntParameter(80, 90, default=85, space="buy", optimize=True)
    stoch_lower = IntParameter(10, 20, default=15, space="buy", optimize=True)
    
    # Bollinger Bands parameters
    bb_window = IntParameter(10, 20, default=14, space="buy", optimize=True)
    bb_std = DecimalParameter(1, 2, default=1.5, decimals=1, space="buy", optimize=True)
    
    # MACD parameters
    macd_fast = IntParameter(10, 20, default=12, space="buy", optimize=True)
    macd_slow = IntParameter(20, 30, default=26, space="buy", optimize=True)
    macd_signal = IntParameter(5, 10, default=6, space="buy", optimize=True)
    
    # ATR parameters
    atr_period = IntParameter(10, 15, default=12, space="buy", optimize=True)
    atr_multiplier = DecimalParameter(0.5, 2.0, default=0.9, decimals=1, space="buy", optimize=True)
    
    # Supertrend parameters
    supertrend_period = IntParameter(5, 20, default=10, space="buy", optimize=True)
    supertrend_multiplier = DecimalParameter(1.0, 4.0, default=2.0, decimals=1, space="buy", optimize=True)
    
    # --- Nouveaux paramètres pour les indicateurs supplémentaires ---
    # CCI parameters
    cci_period = IntParameter(10, 30, default=14, space="buy", optimize=True)
    cci_upper = IntParameter(80, 150, default=100, space="buy", optimize=True)
    cci_lower = IntParameter(-150, -80, default=-100, space="buy", optimize=True)
    
    # Keltner Channel parameters
    kc_period = IntParameter(10, 30, default=20, space="buy", optimize=True)
    kc_atr_multiplier = DecimalParameter(1.0, 2.5, default=1.5, decimals=1, space="buy", optimize=True)
    
    # ADX/DMI parameters
    adx_period = IntParameter(10, 30, default=14, space="buy", optimize=True)
    adx_threshold = IntParameter(15, 30, default=20, space="buy", optimize=True)
    
    # Fractals parameters
    fractal_period = IntParameter(1, 5, default=2, space="buy", optimize=True)
    
    # --- Thresholds for new conditions ---
    # VWAP thresholds
    vwap_above = BooleanParameter(default=True, space="buy", optimize=True)
    vwap_below = BooleanParameter(default=True, space="buy", optimize=True)
    
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False
    }

    @property
    def plot_config(self):
        return {
            # Main plot indicators (Moving averages, ...)
            "main_plot": {
                "ema3": {},
                "ema8": {},
                "ema13": {},
                "vwap": {"color": "blue"},
                "supertrend": {"color": "red"},
                "ha_close": {"color": "green"},
                "ha_open": {"color": "red"},
                "kc_upper": {"color": "purple"},
                "kc_middle": {"color": "purple"},
                "kc_lower": {"color": "purple"},
            },
            "subplots": {
                # Subplots - each dict defines one additional plot
                "MACD": {
                    "macd": {"color": "blue"},
                    "macdsignal": {"color": "orange"},
                },
                "RSI": {
                    "rsi": {"color": "red"},
                },
                "Stochastic": {
                    "stoch_k": {"color": "blue"},
                    "stoch_d": {"color": "orange"},
                },
                "Bollinger": {
                    "bb_upperband": {"color": "gray"},
                    "bb_middleband": {"color": "gray"},
                    "bb_lowerband": {"color": "gray"},
                    "bb_squeeze": {"color": "purple"},
                },
                "CCI": {
                    "cci": {"color": "blue"},
                },
                "ADX": {
                    "adx": {"color": "blue"},
                    "plus_di": {"color": "green"},
                    "minus_di": {"color": "red"},
                },
                "Fractals": {
                    "fractals_bullish": {"color": "green"},
                    "fractals_bearish": {"color": "red"},
                }
            }
        }
    
    def bot_loop_start(self, **kwargs) -> None:
        """
        Called at the start of the bot iteration (one loop).
        Might be used to perform pair-independent tasks
        (e.g. gather some remote resource for comparison)
        :param **kwargs: Ensure to keep this here so updates to this won't break your strategy.
        """
        if not hasattr(self, 'exchange') or self.exchange is None:
            self.exchange = self.dp._exchange
            logger.info(f"Exchange initialized: {self.exchange}")

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                        proposed_stake: float, min_stake: Optional[float], max_stake: float,
                        entry_tag: Optional[str], side: str, **kwargs) -> float:
        """
        Customize stake size for each new trade. This method is called for each new trade.
        """
        # Calculer le capital total actuel (incluant les positions ouvertes)
        total_capital = self.wallets.get_total_stake_amount()
    
        # Calculer 15% du capital total
        stake_amount = total_capital * 0.15
    
        return stake_amount

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
            proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
            side: str, **kwargs) -> float:
        """
        Customize leverage for each new trade. This method is only called in futures mode.

        :param pair: Pair that's currently analyzed
        :param current_time: Current time
        :param current_rate: Current rate
        :param proposed_leverage: Leverage proposed by the strategy
        :param max_leverage: Max leverage allowed on this pair
        :param entry_tag: Optional entry_tag (buy_tag) if provided with the buy signal
        :param side: 'long' or 'short' - indicating the direction of the proposed trade
        :return: A leverage value, which is between 1.0 and max_leverage
        """
        return 5.0

    def informative_pairs(self):
        """
        Define additional, informative pair/interval combinations to be cached from the exchange.
        These pair/interval combinations are non-tradeable, unless they are part
        of the whitelist as well.
        For more information, please consult the documentation
        :return: List of tuples in the format (pair, interval)
            Sample: return [("ETH/USDT", "5m"),
                            ("BTC/USDT", "15m"),
                            ]
        """
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Adds several different TA indicators to the given DataFrame

        Performance Note: For the best performance be frugal on the number of indicators
        you are using. Let uncomment only the indicator you are using in your strategies
        or your hyperopt configuration, otherwise you will waste your memory and CPU usage.
        :param dataframe: Dataframe with data from the exchange
        :param metadata: Additional information, like the currently traded pair
        :return: a Dataframe with all mandatory indicators for the strategies
        """

        # 1. EMA courts (Exponential Moving Averages)
        dataframe["ema3"] = ta.EMA(dataframe, timeperiod=3)
        dataframe["ema8"] = ta.EMA(dataframe, timeperiod=8)
        dataframe["ema9"] = ta.EMA(dataframe, timeperiod=9)
        dataframe["ema13"] = ta.EMA(dataframe, timeperiod=13)
        dataframe["ema20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe['ema21'] = ta.EMA(dataframe, timeperiod=21)
        dataframe['ema50'] = ta.EMA(dataframe, timeperiod=50)

        dataframe['tema9'] = ta.TEMA(dataframe, timeperiod=9)
        dataframe['dema9'] = ta.DEMA(dataframe, timeperiod=9)

        # 2. RSI (Relative Strength Index)
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)

        # 3. Stochastic Oscillator
        stoch = ta.STOCH(dataframe, 
                         fastk_period=self.stoch_k.value, 
                         slowk_period=3, 
                         slowd_period=self.stoch_d.value)
        dataframe['stoch_k'] = stoch['slowk']
        dataframe['stoch_d'] = stoch['slowd']

        # 4. Bollinger Bands - Optimisé pour éviter les recalculs
        typical_price = qtpylib.typical_price(dataframe)
        bollinger = qtpylib.bollinger_bands(typical_price, 
                                           window=self.bb_window.value, 
                                           stds=self.bb_std.value)
        dataframe["bb_lowerband"] = bollinger["lower"]
        dataframe["bb_middleband"] = bollinger["mid"]
        dataframe["bb_upperband"] = bollinger["upper"]
        dataframe["bb_percent"] = (
            (dataframe["close"] - dataframe["bb_lowerband"]) /
            (dataframe["bb_upperband"] - dataframe["bb_lowerband"])
        )
        dataframe["bb_width"] = (
            (dataframe["bb_upperband"] - dataframe["bb_lowerband"]) / dataframe["bb_middleband"]
        )
        
        # Indicateur de compression/squeeze pour détecter les breakouts
        dataframe['bb_squeeze'] = dataframe['bb_width'] < dataframe['bb_width'].rolling(window=20).mean() * 0.8

        # 5. MACD (Moving Average Convergence Divergence)
        macd = ta.MACD(dataframe, 
                       fastperiod=self.macd_fast.value, 
                       slowperiod=self.macd_slow.value, 
                       signalperiod=self.macd_signal.value)
        dataframe["macd"] = macd['macd']
        dataframe["macdsignal"] = macd['macdsignal']
        dataframe["macdhist"] = macd['macdhist']

        # 6. VWAP (Volume Weighted Average Price)
        dataframe['vwap'] = qtpylib.rolling_vwap(dataframe)

        # 7. ATR (Average True Range)
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=self.atr_period.value)

        # 8. Supertrend
        dataframe = self.supertrend(dataframe, 
                                   atr_period=self.supertrend_period.value, 
                                   multiplier=self.supertrend_multiplier.value)
        
        # 9. Heikin Ashi - pour une meilleure visualisation des tendances
        dataframe['ha_close'] = (dataframe['open'] + dataframe['high'] + dataframe['low'] + dataframe['close']) / 4
        dataframe['ha_open'] = (dataframe['open'] + dataframe['close']) / 2
        dataframe['ha_high'] = dataframe[['high', 'open', 'close']].max(axis=1)
        dataframe['ha_low'] = dataframe[['low', 'open', 'close']].min(axis=1)
        dataframe['ha_trend'] = np.where(dataframe['ha_close'] > dataframe['ha_open'], 1, -1)
        
        # 10. CCI (Commodity Channel Index) - Très réactif en 1m
        dataframe['cci'] = ta.CCI(dataframe, timeperiod=self.cci_period.value)
        
        # 11. Keltner Channels - Volatilité directionnelle
        dataframe['kc_middle'] = ta.EMA(dataframe, timeperiod=self.kc_period.value)
        dataframe['kc_upper'] = dataframe['kc_middle'] + (self.kc_atr_multiplier.value * dataframe['atr'])
        dataframe['kc_lower'] = dataframe['kc_middle'] - (self.kc_atr_multiplier.value * dataframe['atr'])
        
        # 12. ADX/DMI - Force de tendance
        dataframe['adx'] = ta.ADX(dataframe, timeperiod=self.adx_period.value)
        dataframe['plus_di'] = ta.PLUS_DI(dataframe, timeperiod=self.adx_period.value)
        dataframe['minus_di'] = ta.MINUS_DI(dataframe, timeperiod=self.adx_period.value)
        
        # 13. Fractals - Structure de marché
        dataframe = self.fractals(dataframe, period=self.fractal_period.value)
        
        # --- Indicateurs personnalisés ---
        # Tendance des prix - Score numérique (1 pour haussier, -1 pour baissier)
        dataframe['price_trend'] = np.where(dataframe['close'] > dataframe['ema8'], 1, -1)
        
        # Force de la tendance
        dataframe['trend_strength'] = abs(dataframe['ema3'] - dataframe['ema13']) / dataframe['ema13'] * 100
        
        # Volatilité relative
        dataframe['relative_volatility'] = dataframe['atr'] / dataframe['close'] * 100
        
        # Volume relatif
        dataframe['relative_volume'] = dataframe['volume'] / dataframe['volume'].rolling(window=20).mean()
        
        # Momentum du prix
        dataframe['price_momentum'] = (dataframe['close'] - dataframe['close'].shift(5)) / dataframe['close'].shift(5) * 100
        
        # Force de la tendance ADX
        dataframe['trend_strength_adx'] = np.where(dataframe['adx'] > self.adx_threshold.value, 1, 0)
        
        # Direction de la tendance DMI
        dataframe['trend_direction_dmi'] = np.where(dataframe['plus_di'] > dataframe['minus_di'], 1, -1)

        dataframe['mfi'] = ta.MFI(dataframe, timeperiod=14)

        dataframe['zscore'] = (dataframe['close'] - dataframe['bb_middleband']) / (dataframe['bb_upperband'] - dataframe['bb_lowerband'])

        dataframe['in_consolidation'] = (dataframe['bb_width'] < dataframe['bb_width'].rolling(window=20).mean() * 0.5)

        dataframe['donchian_upper'] = dataframe['high'].rolling(window=20).max()
        dataframe['donchian_lower'] = dataframe['low'].rolling(window=20).min()
        dataframe['donchian_mid'] = (dataframe['donchian_upper'] + dataframe['donchian_lower']) / 2

        dataframe['obv'] = ta.OBV(dataframe)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, populates the entry signal for the given dataframe.
        :param dataframe: DataFrame
        :param metadata: Additional information, like the currently traded pair
        :return: DataFrame with entry columns populated
        """
        # Initialisation des listes de conditions
        long_conditions = []
        long_conditions_names = []
        long_required = []
        long_required_names = []
        long_immediate = []
        long_immediate_names = []

        short_conditions = []
        short_conditions_names = []
        short_required = []
        short_required_names = []
        short_immediate = []
        short_immediate_names = []

        # ===== CONDITIONS LONG =====
        # Condition d'entrée 1 : RSI < seuil (survente) et croisement haussier du MACD 
        condition_long_1 = (
            (dataframe["rsi"] < self.buy_rsi.value) &  
            (dataframe["macd"] > dataframe["macdsignal"]) &  
            (dataframe["macd"].shift(1) < dataframe["macdsignal"].shift(1))
        )
        long_conditions.append(condition_long_1)
        long_conditions_names.append("cond_01_RSI_MACD_Cross")

        # Condition d'entrée 2 : Prix croise au-dessus du VWAP
        condition_long_2 = (
            (dataframe["close"] > dataframe["vwap"]) &
            (dataframe["close"].shift(1) <= dataframe["vwap"].shift(1))
        )
        long_conditions.append(condition_long_2)
        long_conditions_names.append("cond_02_Close_Above_VWAP")

        # Condition d'entrée 3 : EMA3 croise au-dessus de l'EMA8
        condition_long_3 = (
            (dataframe["ema3"] > dataframe["ema8"]) &
            (dataframe["ema3"].shift(1) <= dataframe["ema8"].shift(1))
        )
        long_conditions.append(condition_long_3)
        long_conditions_names.append("cond_03_EMA3_Crosses_Above_EMA8")

        # Condition d'entrée 4 : Supertrend passe de baissier à haussier
        condition_long_4 = (
            (dataframe["supertrend_direction"] == 1) &
            (dataframe["supertrend_direction"].shift(1) == -1)
        )
        long_conditions.append(condition_long_4)
        long_conditions_names.append("cond_04_Supertrend_Crosses_Up")
        
        # Condition d'entrée 5 : Compression Bollinger (squeeze) suivie d'un breakout (optionnel)
        condition_long_5 = (
            (dataframe["bb_squeeze"].shift(1) == True) &
            (dataframe["close"] > dataframe["bb_upperband"]) &
            (dataframe["close"].shift(1) <= dataframe["bb_upperband"].shift(1))
        )
        long_conditions.append(condition_long_5)
        long_conditions_names.append("cond_05_BB_Squeeze_Breakout")

        condition_long_6 = (
            (dataframe['ema21'] > dataframe['ema50'])
        )
        long_conditions.append(condition_long_6)
        long_conditions_names.append("cond_06_EMA21_GT_EMA50")

        condition_long_7 = (
            (dataframe['close'] > dataframe['donchian_upper']) &
            (dataframe['close'].shift(1) <= dataframe['donchian_upper'].shift(1))
        )
        long_conditions.append(condition_long_7)
        long_conditions_names.append("cond_07_DONCHIAN_BREAKOUT")

        condition_long_8 = (
            (dataframe['obv'] > dataframe['obv'].shift(1)) &
            (dataframe['obv'].shift(1) > dataframe['obv'].shift(2))
        )
        long_conditions.append(condition_long_8)
        long_conditions_names.append("cond_08_OBV_UP_TREND")

        condition_long_9 = (
            (dataframe["rsi"] > 30) &
            (dataframe["rsi"].shift(1) <= 30)
        )
        long_conditions.append(condition_long_9)
        long_conditions_names.append("long_cond_09_RSI_CROSS_ABOVE_30")

        condition_long_10 = (
            (dataframe["ha_close"] > dataframe["ha_open"]) &
            (dataframe["ha_close"] > dataframe["ha_high"].shift(1)) &
            (dataframe["ha_open"] > dataframe["ha_low"].shift(1))
        )
        long_conditions.append(condition_long_10)
        long_conditions_names.append("long_cond_10_HEIKIN_ASHI_BULLISH_CANDLE")

        condition_long_11 = (
            (dataframe["supertrend_direction"] == 1) &
            (dataframe["supertrend_direction"].shift(1) == -1)
        )
        long_conditions.append(condition_long_11)
        long_conditions_names.append("long_cond_11_SUPERTREND_CROSS_BULLISH")

        condition_long_12 = (
            (dataframe["adx"] > 25) &
            (dataframe["plus_di"] > dataframe["minus_di"])
        )
        long_conditions.append(condition_long_12)
        long_conditions_names.append("long_cond_12_ADX_ABOVE_25_TREND_UP")

        condition_long_13 = (
            (dataframe["close"].shift(1) <= dataframe["kc_lower"]) &
            (dataframe["close"] > dataframe["kc_lower"])
        )
        long_conditions.append(condition_long_13)
        long_conditions_names.append("long_cond_13_KC_BOUNCE_LOWER")

        condition_long_14 = (
            (dataframe["rsi"] > 30) &
            (dataframe["rsi"].shift(1) <= 30)
        )
        long_conditions.append(condition_long_14)
        long_conditions_names.append("long_cond_14_RSI_CROSS_ABOVE_30")

        condition_long_15 = (
            (dataframe['ema9'] > dataframe['ema20']) &
            (dataframe['ema20'] > dataframe['ema50'])
        )
        long_conditions.append(condition_long_15)
        long_conditions_names.append("long_cond_15_EMA_STACKED_UP")

        condition_long_16 = (
            (dataframe['close'] > dataframe['bb_upperband']) &
            (dataframe['close'].shift(1) < dataframe['bb_upperband'].shift(1))
        )
        long_conditions.append(condition_long_16)
        long_conditions_names.append("long_cond_16_BB_BREAKOUT")

        condition_long_17 = (
            (dataframe['volume'] > dataframe['volume'].rolling(20).mean())
        )
        long_conditions.append(condition_long_17)
        long_conditions_names.append("long_cond_17_HIGH_VOLUME")

        condition_long_18 = (
            (dataframe['supertrend_direction'] == 1) &
            (dataframe['ha_close'] > dataframe['ha_open'])
        )
        long_conditions.append(condition_long_18)
        long_conditions_names.append("long_cond_18_SUPERTREND_HA_GREEN")

        condition_long_19 = (
            (dataframe["vwap"] > dataframe["ema20"]) &
            (dataframe["close"] > dataframe["vwap"])
        )
        long_conditions.append(condition_long_19)
        long_conditions_names.append("long_cond_19_VWAP_CROSS_EMA")

        condition_long_20 = (
            (dataframe["macd"] > dataframe["macdsignal"]) &
            (dataframe["macd"].diff() > 0)
        )
        long_conditions.append(condition_long_20)
        long_conditions_names.append("long_cond_20_MACD_BULLISH_HISTOGRAM")


        # Requis pour les longs - Fusionné en un seul test de "contexte haussier"
        # Requis 1 : Volume supérieur à la moyenne
        required_long_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean()
        long_required.append(required_long_1)
        long_required_names.append("req_01_VOLUME_ABOVE_AVG")

        # Requis 2 : Contexte haussier (Prix au-dessus de l'EMA13 OU Supertrend haussier)
        required_long_2 = (dataframe['close'] > dataframe['ema13']) | (dataframe['supertrend_direction'] == 1)
        long_required.append(required_long_2)
        long_required_names.append("req_02_BULLISH_CONTEXT")

        required_long_3 = dataframe['price_momentum'] > 0
        long_required.append(required_long_3)
        long_required_names.append("req_03_POSITIVE_MOMENTUM")

        required_long_4 = dataframe['trend_strength_adx'] == 1
        long_required.append(required_long_4)
        long_required_names.append("req_04_STRONG_TREND_ADX")

        # Conditions immédiates pour les longs
        # Immédiat 1 : RSI très bas et croisement haussier du MACD
        immediate_long_1 = (
            (dataframe["rsi"] < 15) &
            (dataframe["macd"] > dataframe["macdsignal"]) &
            (dataframe["macd"].shift(1) <= dataframe["macdsignal"].shift(1))
        )
        long_immediate.append(immediate_long_1)
        long_immediate_names.append("im_01_RSI_VERY_LOW_MACD_CROSS")
        
        # Immédiat 2 : Compression Bollinger (squeeze) suivie d'un breakout fort
        immediate_long_2 = (
            (dataframe["bb_squeeze"].shift(1) == True) &
            (dataframe["close"] > dataframe["bb_upperband"]) &
            (dataframe["close"].shift(1) <= dataframe["bb_upperband"].shift(1)) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean() * 1.5)
        )
        long_immediate.append(immediate_long_2)
        long_immediate_names.append("im_02_BB_SQUEEZE_STRONG_BREAKOUT")

        immediate_long_3 = (
            (dataframe['close'] > dataframe['donchian_upper']) &
            (dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 2)
        )
        long_immediate.append(immediate_long_3)
        long_immediate_names.append("im_03_DONCHIAN_BREAKOUT_VOL_BOOM")

        immediate_long_4 = (
            (dataframe['dema9'] > dataframe['tema9']) &
            (dataframe['dema9'].shift(1) <= dataframe['tema9'].shift(1))
        )
        long_immediate.append(immediate_long_4)
        long_immediate_names.append("im_04_DEMA_TEMA_CROSS_UP")

        immediate_long_5 = (
            (dataframe["rsi"] < 15) &
            (dataframe["macd"] > dataframe["macdsignal"]) &
            (dataframe["macd"].shift(1) <= dataframe["macdsignal"].shift(1))
        )
        long_immediate.append(immediate_long_5)
        long_immediate_names.append("long_im_05_RSI_VERY_LOW_MACD_CROSS_UP")

        immediate_long_6 = (
            (dataframe["close"] <= dataframe["bb_lowerband"]) &
            (dataframe["rsi"] < 30)
        )
        long_immediate.append(immediate_long_6)
        long_immediate_names.append("long_im_06_BB_LOWER_TOUCH_RSI_LOW")

        immediate_long_7 = (
            (dataframe["cci"] < -200) &
            (dataframe["cci"] > dataframe["cci"].shift(1))
        )
        long_immediate.append(immediate_long_7)
        long_immediate_names.append("long_im_07_CCI_VERY_LOW_REVERSAL")

        immediate_long_8 = (
            (dataframe["ha_close"] - dataframe["ha_open"]) > (dataframe["ha_high"] - dataframe["ha_low"]) * 0.6
        )
        long_immediate.append(immediate_long_8)
        long_immediate_names.append("long_im_08_HEIKIN_STRONG_GREEN")

        # ===== CONDITIONS SHORT =====
        # Condition d'entrée short 1 : RSI > seuil (surachat) et croisement baissier du MACD
        condition_short_1 = (
            (dataframe["rsi"] > self.short_rsi_upper.value) &
            (dataframe["macd"] < dataframe["macdsignal"]) &
            (dataframe["macd"].shift(1) >= dataframe["macdsignal"].shift(1))
        )
        short_conditions.append(condition_short_1)
        short_conditions_names.append("short_cond_01_RSI_MACD_Cross")

        # Condition d'entrée short 2 : Prix croise en-dessous du VWAP
        condition_short_2 = (
            (dataframe["close"] < dataframe["vwap"]) &
            (dataframe["close"].shift(1) >= dataframe["vwap"].shift(1))
        )
        short_conditions.append(condition_short_2)
        short_conditions_names.append("short_cond_02_Close_Below_VWAP")

        # Condition d'entrée short 3 : Le prix est sous la bande moyenne de Bollinger avec RSI en zone de force baissière
        condition_short_3 = (
            (dataframe["close"] < dataframe["bb_middleband"]) &
            (dataframe["rsi"] < 50)
        )
        short_conditions.append(condition_short_3)
        short_conditions_names.append("short_cond_03_CLOSE_BELOW_BB_MIDDLE_RSI_BEARISH")

        # Condition d'entrée short 4 : Stochastic en zone de surachat et croisement baissier
        condition_short_4 = (
            (dataframe["stoch_k"] > self.short_stoch_upper.value) &
            (dataframe["stoch_k"] < dataframe["stoch_d"]) &
            (dataframe["stoch_k"].shift(1) >= dataframe["stoch_d"].shift(1))
        )
        short_conditions.append(condition_short_4)
        short_conditions_names.append("short_cond_04_Stoch_Overbought_Cross")

        # Condition d'entrée short 5 : EMA3 croise en-dessous de l'EMA8
        condition_short_5 = (
            (dataframe["ema3"] < dataframe["ema8"]) &
            (dataframe["ema3"].shift(1) >= dataframe["ema8"].shift(1))
        )
        short_conditions.append(condition_short_5)
        short_conditions_names.append("short_cond_05_EMA3_Crosses_Below_EMA8")

        # Condition d'entrée short 6 : Supertrend passe de haussier à baissier
        condition_short_6 = (
            (dataframe["supertrend_direction"] == -1) &
            (dataframe["supertrend_direction"].shift(1) == 1)
        )
        short_conditions.append(condition_short_6)
        short_conditions_names.append("short_cond_06_Supertrend_Crosses_Down")
        
        # Condition d'entrée short 7 : Compression Bollinger (squeeze) suivie d'un breakout baissier
        condition_short_7 = (
            (dataframe["bb_squeeze"].shift(1) == True) &
            (dataframe["close"] < dataframe["bb_lowerband"]) &
            (dataframe["close"].shift(1) >= dataframe["bb_lowerband"].shift(1))
        )
        short_conditions.append(condition_short_7)
        short_conditions_names.append("short_cond_07_BB_Squeeze_Breakdown")
        
        # Condition d'entrée short 8 : CCI en zone de surachat et descend
        condition_short_8 = (
            (dataframe["cci"] > self.cci_upper.value) &
            (dataframe["cci"] < dataframe["cci"].shift(1))
        )
        short_conditions.append(condition_short_8)
        short_conditions_names.append("short_cond_08_CCI_Overbought_Falling")
        
        # Condition d'entrée short 9 : Prix touche la bande supérieure de Keltner et retombe
        condition_short_9 = (
            (dataframe["close"] >= dataframe["kc_upper"]) &
            (dataframe["close"] < dataframe["close"].shift(1))
        )
        short_conditions.append(condition_short_9)
        short_conditions_names.append("short_cond_09_Keltner_Upper_Drop")
        
        # Condition d'entrée short 10 : Fractale baissière formée
        condition_short_10 = (dataframe["fractals_bearish"] == 1)
        short_conditions.append(condition_short_10)
        short_conditions_names.append("short_cond_10_Bearish_Fractal")

        condition_short_11 = (
            (dataframe["supertrend_direction"] == -1) &
            (dataframe["supertrend_direction"].shift(1) == 1)
        )
        short_conditions.append(condition_short_11)
        short_conditions_names.append("short_cond_11_SUPERTREND_CROSS_BEARISH")

        condition_short_12 = (
            (dataframe["rsi"] < 70) &
            (dataframe["rsi"].shift(1) >= 70)
        )
        short_conditions.append(condition_short_12)
        short_conditions_names.append("short_cond_12_RSI_CROSS_BELOW_70")

        condition_short_13 = (
            (dataframe["close"] < dataframe["bb_lowerband"]) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean() * 1.5)
        )
        short_conditions.append(condition_short_13)
        short_conditions_names.append("short_cond_13_BB_BREAKDOWN_WITH_VOL")

        condition_short_14 = (
            (dataframe["close"].shift(1) >= dataframe["kc_upper"]) &
            (dataframe["close"] < dataframe["kc_upper"])
        )
        short_conditions.append(condition_short_14)
        short_conditions_names.append("short_cond_14_KC_TOUCH_DROP")

        # Requis pour les shorts
        # Requis 1 : Volume supérieur à la moyenne
        required_short_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean()
        short_required.append(required_short_1)
        short_required_names.append("short_req_01_VOLUME_ABOVE_AVG")

        # Requis 2 : ATR suffisant pour le scalping
        required_short_2 = dataframe['atr'] > dataframe['atr'].rolling(window=20).mean() * 0.8
        short_required.append(required_short_2)
        short_required_names.append("short_req_02_ATR_SUFFICIENT")

        # Requis 3 : Prix en-dessous de l'EMA13 (tendance baissière)
        required_short_3 = dataframe['close'] < dataframe['ema13']
        short_required.append(required_short_3)
        short_required_names.append("short_req_03_PRICE_BELOW_EMA13")
        
        # Requis 4 : Heikin Ashi confirme la tendance baissière
        required_short_4 = (dataframe['ha_close'] < dataframe['ha_open']) & (dataframe['price_trend'] == -1)
        short_required.append(required_short_4)
        short_required_names.append("short_req_04_HEIKIN_ASHI_BEARISH")
        
        # Requis 5 : ADX indique une tendance forte
        required_short_5 = (dataframe['adx'] > self.adx_threshold.value) & (dataframe['trend_direction_dmi'] == -1)
        short_required.append(required_short_5)
        short_required_names.append("short_req_05_ADX_STRONG_TREND")

        required_short_6 = dataframe['close'] < dataframe['kc_middle']
        short_required.append(required_short_6)
        short_required_names.append("short_req_06_KELTNER_BELOW_MIDDLE")

        required_short_7 = dataframe['macd'] < 0
        short_required.append(required_short_7)
        short_required_names.append("short_req_07_MACD_BELOW_ZERO")

        required_short_8 = (
            (dataframe["ema3"] < dataframe["ema8"]) &
            (dataframe["rsi"] < 50) &
            (dataframe["supertrend_direction"] == -1)
        )
        short_required.append(required_short_8)
        short_required_names.append("short_req_08_TREND_CONFIRM_MULTI_INDICATOR")

        immediate_short_9 = (
            (dataframe["close"].shift(1) >= dataframe["bb_upperband"]) &
            (dataframe["close"] < dataframe["bb_upperband"])
        )
        short_immediate.append(immediate_short_9)
        short_immediate_names.append("short_im_09_PRICE_REJECTION_BB_UPPER")

        immediate_short_10 = (
            (dataframe["close"] < dataframe["open"]) &
            ((dataframe["open"] - dataframe["close"]) > dataframe["close"] * 0.007) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean() * 1.5)
        )
        short_immediate.append(immediate_short_10)
        short_immediate_names.append("short_im_10_BIG_RED_CANDLE_VOL_SPIKE")

        # Conditions immédiates pour les shorts
        # Immédiat 1 : RSI très haut et croisement baissier du MACD
        immediate_short_1 = (
            (dataframe["rsi"] > 85) &
            (dataframe["macd"] < dataframe["macdsignal"]) &
            (dataframe["macd"].shift(1) >= dataframe["macdsignal"].shift(1))
        )
        short_immediate.append(immediate_short_1)
        short_immediate_names.append("short_im_01_RSI_VERY_HIGH_MACD_CROSS")
        
        # Immédiat 2 : Prix touche la bande supérieure de Bollinger avec RSI > 80
        immediate_short_2 = (
            (dataframe["close"] >= dataframe["bb_upperband"]) &
            (dataframe["rsi"] > 80)
        )
        short_immediate.append(immediate_short_2)
        short_immediate_names.append("short_im_02_PRICE_TOUCHES_BB_UPPER_RSI_HIGH")
        
        # Immédiat 3 : Compression Bollinger (squeeze) suivie d'un breakdown fort
        immediate_short_3 = (
            (dataframe["bb_squeeze"].shift(1) == True) &
            (dataframe["close"] < dataframe["bb_lowerband"]) &
            (dataframe["close"].shift(1) >= dataframe["bb_lowerband"].shift(1)) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean() * 1.5)
        )
        short_immediate.append(immediate_short_3)
        short_immediate_names.append("short_im_03_BB_SQUEEZE_STRONG_BREAKDOWN")
        
        # Immédiat 4 : CCI très haut et descend fortement
        immediate_short_4 = (
            (dataframe["cci"] > 200) &
            (dataframe["cci"] < dataframe["cci"].shift(1) * 0.9)
        )
        short_immediate.append(immediate_short_4)
        short_immediate_names.append("short_im_04_CCI_VERY_HIGH_STRONG_DROP")

        immediate_short_5 = (
            (dataframe["adx"] > 25) &  # ou self.adx_threshold.value
            (dataframe["minus_di"] > dataframe["plus_di"])
        )
        short_immediate.append(immediate_short_5)
        short_immediate_names.append("short_im_05_STRONG_ADX_SELL_MOMENTUM")

        immediate_short_6 = (
            (dataframe["rsi"].shift(1) > 80) &
            (dataframe["rsi"] < 65)
        )
        short_immediate.append(immediate_short_6)
        short_immediate_names.append("short_im_06_RSI_DROP_SHARP")

        immediate_short_7 = (
            (dataframe["stoch_k"] < dataframe["stoch_d"]) &
            (dataframe["stoch_k"].shift(1) > dataframe["stoch_d"].shift(1)) &
            (dataframe["stoch_k"] > 80)
        )
        short_immediate.append(immediate_short_7)
        short_immediate_names.append("short_im_07_STOCH_DIVERGENCE_DROP")

        immediate_short_8 = (
            (dataframe["ha_open"] - dataframe["ha_close"]) > (dataframe["ha_high"] - dataframe["ha_low"]) * 0.6
        )
        short_immediate.append(immediate_short_8)
        short_immediate_names.append("short_im_08_HEIKIN_BIG_RED")

        # Compter le nombre de conditions remplies
        long_required_count = np.sum(long_required, axis=0)
        long_condition_count = np.sum(long_conditions, axis=0)
        long_immediate_count = np.sum(long_immediate, axis=0)

        short_required_count = np.sum(short_required, axis=0)
        short_condition_count = np.sum(short_conditions, axis=0)
        short_immediate_count = np.sum(short_immediate, axis=0)

        # Signaux d'entrée avec condition_minimum séparé
        dataframe['enter_long'] = ((long_condition_count >= self.condition_minimum_long.value) & (long_required_count >= self.required_minimum_long.value)) | (long_immediate_count >= 1)
        dataframe['enter_short'] = ((short_condition_count >= self.condition_minimum_short.value) & (short_required_count >= self.required_minimum_short.value)) | (short_immediate_count >= 1)

        # Attribution des tags
        dataframe['enter_tag'] = ''
        
        # Tags pour les longs
        for i, condition in enumerate(long_conditions):
            dataframe.loc[condition & (dataframe['enter_long'] == 1), 'enter_tag'] += f"{long_conditions_names[i]}|"
        for i, required in enumerate(long_required):
            dataframe.loc[required & (dataframe['enter_long'] == 1), 'enter_tag'] += f"{long_required_names[i]}|"
        for i, immediate in enumerate(long_immediate):
            dataframe.loc[immediate & (dataframe['enter_long'] == 1), 'enter_tag'] += f"{long_immediate_names[i]}|"

        # Tags pour les shorts
        for i, condition in enumerate(short_conditions):
            dataframe.loc[condition & (dataframe['enter_short'] == 1), 'enter_tag'] += f"{short_conditions_names[i]}|"
        for i, required in enumerate(short_required):
            dataframe.loc[required & (dataframe['enter_short'] == 1), 'enter_tag'] += f"{short_required_names[i]}|"
        for i, immediate in enumerate(short_immediate):
            dataframe.loc[immediate & (dataframe['enter_short'] == 1), 'enter_tag'] += f"{short_immediate_names[i]}|"

        # Supprimer le dernier '|' du tag
        dataframe['enter_tag'] = dataframe['enter_tag'].str.rstrip('|')

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, populates the exit signal for the given dataframe.
        :param dataframe: DataFrame
        :param metadata: Additional information, like the currently traded pair
        :return: DataFrame with exit columns populated
        """
        # Conditions de sortie long
        long_exit_conditions = []
        long_exit_conditions_names = []
        long_exit_imediate = []
        long_exit_imediate_names = []

        # Conditions de sortie short
        short_exit_conditions = []
        short_exit_conditions_names = []
        short_exit_imediate = []
        short_exit_imediate_names = []

        # ===== CONDITIONS DE SORTIE LONG =====
        # Sortie longue : RSI > seuil (surachat) ou croisement baissier MACD
        condition_exit_long_1 = (
            (dataframe["rsi"] > self.sell_rsi.value) |
            (
                (dataframe["macd"] < dataframe["macdsignal"]) &
                (dataframe["macd"].shift(1) >= dataframe["macdsignal"].shift(1))
            )
        )
        long_exit_conditions.append(condition_exit_long_1)
        long_exit_conditions_names.append("exit_RSI_MACD_Down")

        # Sortie longue : Prix touche la bande supérieure de Bollinger
        condition_exit_long_2 = (dataframe["close"] > dataframe["bb_upperband"])
        long_exit_conditions.append(condition_exit_long_2)
        long_exit_conditions_names.append("exit_CLOSE_ABOVE_BB_UPPER")

        # Sortie longue : Croisement baissier EMA3 / EMA8
        condition_exit_long_3 = (
            (dataframe["ema3"] < dataframe["ema8"]) &
            (dataframe["ema3"].shift(1) >= dataframe["ema8"].shift(1))
        )
        long_exit_conditions.append(condition_exit_long_3)
        long_exit_conditions_names.append("exit_EMA_CROSS_DOWN")

        # Sortie longue : Stochastic en zone de surachat
        condition_exit_long_4 = (
            (dataframe["stoch_k"] > self.stoch_upper.value) &
            (dataframe["stoch_k"] < dataframe["stoch_d"])
        )
        long_exit_conditions.append(condition_exit_long_4)
        long_exit_conditions_names.append("exit_Stoch_Overbought")

        # Sortie longue : Supertrend passe de haussier à baissier
        condition_exit_long_5 = (
            (dataframe["supertrend_direction"] == -1) &
            (dataframe["supertrend_direction"].shift(1) == 1)
        )
        long_exit_conditions.append(condition_exit_long_5)
        long_exit_conditions_names.append("exit_Supertrend_Crosses_Down")
        
        # Sortie longue : Heikin Ashi passe à baissier
        condition_exit_long_6 = (
            (dataframe['ha_close'] < dataframe['ha_open']) &
            (dataframe['ha_close'].shift(1) >= dataframe['ha_open'].shift(1))
        )
        long_exit_conditions.append(condition_exit_long_6)
        long_exit_conditions_names.append("exit_HEIKIN_ASHI_BEARISH")
        
        # Sortie longue : CCI en zone de surachat
        condition_exit_long_7 = (dataframe["cci"] > self.cci_upper.value)
        long_exit_conditions.append(condition_exit_long_7)
        long_exit_conditions_names.append("exit_CCI_OVERBOUGHT")
        
        # Sortie longue : Prix touche la bande supérieure de Keltner
        condition_exit_long_8 = (dataframe["close"] > dataframe["kc_upper"])
        long_exit_conditions.append(condition_exit_long_8)
        long_exit_conditions_names.append("exit_CLOSE_ABOVE_KC_UPPER")
        
        # Sortie longue : Fractale baissière formée
        condition_exit_long_9 = (dataframe["fractals_bearish"] == 1)
        long_exit_conditions.append(condition_exit_long_9)
        long_exit_conditions_names.append("exit_BEARISH_FRACTAL")
        
        # Sortie longue : ADX indique un affaiblissement de la tendance haussière
        condition_exit_long_10 = (
            (dataframe['adx'] < self.adx_threshold.value) & 
            (dataframe['trend_direction_dmi'] == -1)
        )
        long_exit_conditions.append(condition_exit_long_10)
        long_exit_conditions_names.append("exit_ADX_WEAK_TREND")

        # Conditions immédiates de sortie longue
        long_exit_imediate_1 = (
            (dataframe["rsi"] > 85) &
            (dataframe["close"] > dataframe["bb_upperband"])
        )
        long_exit_imediate.append(long_exit_imediate_1)
        long_exit_imediate_names.append("exit_RSI_VERY_HIGH_BB_UPPER")
        
        # Sortie immédiate : Compression Bollinger (squeeze) suivie d'un breakdown
        long_exit_imediate_2 = (
            (dataframe["bb_squeeze"].shift(1) == True) &
            (dataframe["close"] < dataframe["bb_lowerband"]) &
            (dataframe["close"].shift(1) >= dataframe["bb_lowerband"].shift(1))
        )
        long_exit_imediate.append(long_exit_imediate_2)
        long_exit_imediate_names.append("exit_BB_SQUEEZE_BREAKDOWN")
        
        # Sortie immédiate : CCI très haut et descend fortement
        long_exit_imediate_3 = (
            (dataframe["cci"] > 200) &
            (dataframe["cci"] < dataframe["cci"].shift(1) * 0.9)
        )
        long_exit_imediate.append(long_exit_imediate_3)
        long_exit_imediate_names.append("exit_CCI_VERY_HIGH_STRONG_DROP")

        # ===== CONDITIONS DE SORTIE SHORT =====
        # Sortie short : RSI < seuil (survente) ou croisement haussier MACD
        condition_exit_short_1 = (
            (dataframe["rsi"] < 30) |
            (
                (dataframe["macd"] > dataframe["macdsignal"]) &
                (dataframe["macd"].shift(1) <= dataframe["macdsignal"].shift(1))
            )
        )
        short_exit_conditions.append(condition_exit_short_1)
        short_exit_conditions_names.append("exit_RSI_MACD_Up")

        # Sortie short : Prix touche la bande inférieure de Bollinger
        condition_exit_short_2 = (dataframe["close"] < dataframe["bb_lowerband"])
        short_exit_conditions.append(condition_exit_short_2)
        short_exit_conditions_names.append("exit_CLOSE_BELOW_BB_LOWER")

        # Sortie short : Croisement haussier EMA3 / EMA8
        condition_exit_short_3 = (
            (dataframe["ema3"] > dataframe["ema8"]) &
            (dataframe["ema3"].shift(1) <= dataframe["ema8"].shift(1))
        )
        short_exit_conditions.append(condition_exit_short_3)
        short_exit_conditions_names.append("exit_EMA_CROSS_UP")

        # Sortie short : Stochastic en zone de survente
        condition_exit_short_4 = (
            (dataframe["stoch_k"] < 20) &
            (dataframe["stoch_k"] > dataframe["stoch_d"])
        )
        short_exit_conditions.append(condition_exit_short_4)
        short_exit_conditions_names.append("exit_Stoch_Oversold")

        # Sortie short : Supertrend passe de baissier à haussier
        condition_exit_short_5 = (
            (dataframe["supertrend_direction"] == 1) &
            (dataframe["supertrend_direction"].shift(1) == -1)
        )
        short_exit_conditions.append(condition_exit_short_5)
        short_exit_conditions_names.append("exit_Supertrend_Crosses_Up")
        
        # Sortie short : Heikin Ashi passe à haussier
        condition_exit_short_6 = (
            (dataframe['ha_close'] > dataframe['ha_open']) &
            (dataframe['ha_close'].shift(1) <= dataframe['ha_open'].shift(1))
        )
        short_exit_conditions.append(condition_exit_short_6)
        short_exit_conditions_names.append("exit_HEIKIN_ASHI_BULLISH")
        
        # Sortie short : CCI en zone de survente
        condition_exit_short_7 = (dataframe["cci"] < self.cci_lower.value)
        short_exit_conditions.append(condition_exit_short_7)
        short_exit_conditions_names.append("exit_CCI_OVERSOLD")
        
        # Sortie short : Prix touche la bande inférieure de Keltner
        condition_exit_short_8 = (dataframe["close"] < dataframe["kc_lower"])
        short_exit_conditions.append(condition_exit_short_8)
        short_exit_conditions_names.append("exit_CLOSE_BELOW_KC_LOWER")
        
        # Sortie short : Fractale haussière formée
        condition_exit_short_9 = (dataframe["fractals_bullish"] == 1)
        short_exit_conditions.append(condition_exit_short_9)
        short_exit_conditions_names.append("exit_BULLISH_FRACTAL")
        
        # Sortie short : ADX indique un affaiblissement de la tendance baissière
        condition_exit_short_10 = (
            (dataframe['adx'] < self.adx_threshold.value) & 
            (dataframe['trend_direction_dmi'] == 1)
        )
        short_exit_conditions.append(condition_exit_short_10)
        short_exit_conditions_names.append("exit_ADX_WEAK_TREND")

        # Conditions immédiates de sortie courte
        short_exit_imediate_1 = (
            (dataframe["rsi"] < 15) &
            (dataframe["close"] < dataframe["bb_lowerband"])
        )
        short_exit_imediate.append(short_exit_imediate_1)
        short_exit_imediate_names.append("exit_RSI_VERY_LOW_BB_LOWER")
        
        # Sortie immédiate : Compression Bollinger (squeeze) suivie d'un breakout
        short_exit_imediate_2 = (
            (dataframe["bb_squeeze"].shift(1) == True) &
            (dataframe["close"] > dataframe["bb_upperband"]) &
            (dataframe["close"].shift(1) <= dataframe["bb_upperband"].shift(1))
        )
        short_exit_imediate.append(short_exit_imediate_2)
        short_exit_imediate_names.append("exit_BB_SQUEEZE_BREAKOUT")
        
        # Sortie immédiate : CCI très bas et remonte fortement
        short_exit_imediate_3 = (
            (dataframe["cci"] < -200) &
            (dataframe["cci"] > dataframe["cci"].shift(1) * 1.1)
        )
        short_exit_imediate.append(short_exit_imediate_3)
        short_exit_imediate_names.append("exit_CCI_VERY_LOW_STRONG_RISE")

        # Compter le nombre de conditions remplies
        long_exit_imediate_count = np.sum(long_exit_imediate, axis=0)
        long_exit_conditions_count = np.sum(long_exit_conditions, axis=0)
        
        short_exit_imediate_count = np.sum(short_exit_imediate, axis=0)
        short_exit_conditions_count = np.sum(short_exit_conditions, axis=0)

        # Créer les signaux de sortie avec minimum de conditions
        dataframe['exit_long'] = (long_exit_conditions_count >= self.sell_condition_minimum_long.value) | (long_exit_imediate_count >= 1)
        dataframe['exit_short'] = (short_exit_conditions_count >= self.sell_condition_minimum_short.value) | (short_exit_imediate_count >= 1)

        # Attribution des tags de sortie
        dataframe['exit_tag'] = ''
        
        # Tags pour les sorties long
        for i, condition in enumerate(long_exit_conditions):
            dataframe.loc[condition & (dataframe['exit_long'] == 1), 'exit_tag'] += f"{long_exit_conditions_names[i]}|"
        
        # Tags pour les sorties short
        for i, condition in enumerate(short_exit_conditions):
            dataframe.loc[condition & (dataframe['exit_short'] == 1), 'exit_tag'] += f"{short_exit_conditions_names[i]}|"

        # Supprimer le dernier '|' du tag
        dataframe['exit_tag'] = dataframe['exit_tag'].str.rstrip('|')

        return dataframe

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        """
        Custom exit signal logic, returning the exit signal name if the exit should be triggered.
        """
        # Exemple : sortie si le profit est supérieur à 2%
        if current_profit > 0.02:
            return "take_profit_2_percent"
            
        # Exemple : sortie si la perte est supérieure à 1%
        if current_profit < -0.01:
            return "stop_loss_1_percent"
            
        return None  # Ne sort pas

    def supertrend(self, dataframe: DataFrame, atr_period: int = 10, multiplier: float = 3.0) -> DataFrame:
        """Calcule l'indicateur Supertrend"""
        df = dataframe.copy()
        hl2 = (df['high'] + df['low']) / 2
        # Recalcule l'ATR si nécessaire ou utilise celui existant
        if 'atr' not in df.columns:
            df['atr'] = ta.ATR(df['high'], df['low'], df['close'], timeperiod=atr_period)
        
        df['upperband'] = hl2 + (multiplier * df['atr'])
        df['lowerband'] = hl2 - (multiplier * df['atr'])
        df['in_uptrend'] = True

        for current in range(1, len(df)):
            previous = current - 1
            if df['close'][current] > df['upperband'][previous]:
                df.loc[current, 'in_uptrend'] = True
            elif df['close'][current] < df['lowerband'][previous]:
                df.loc[current, 'in_uptrend'] = False
            else:
                df.loc[current, 'in_uptrend'] = df['in_uptrend'][previous]
                if df['in_uptrend'][current] and df['lowerband'][current] < df['lowerband'][previous]:
                    df.loc[current, 'lowerband'] = df['lowerband'][previous]
                if not df['in_uptrend'][current] and df['upperband'][current] > df['upperband'][previous]:
                    df.loc[current, 'upperband'] = df['upperband'][previous]

        # Crée la colonne Supertrend basée sur la tendance
        df['supertrend'] = np.where(df['in_uptrend'], df['lowerband'], df['upperband'])
        # Ajoute une colonne de direction pour faciliter les conditions
        df['supertrend_direction'] = np.where(df['in_uptrend'], 1, -1)
        
        # Copie les colonnes nécessaires dans le dataframe original
        dataframe['supertrend'] = df['supertrend']
        dataframe['supertrend_direction'] = df['supertrend_direction']
        
        return dataframe 

    def fractals(self, dataframe: DataFrame, period: int = 3) -> DataFrame:
        """
        Calcule les fractales de Bill Williams (Bearish et Bullish)
        
        :param dataframe: DataFrame avec les données OHLCV
        :param period: Période pour les fractales (par défaut 3)
        :return: DataFrame avec les colonnes fractals_bearish et fractals_bullish
        """
        df = dataframe.copy()
        
        # Fractales baissières (Bearish)
        df['fractals_bearish'] = 0
        for i in range(period, len(df) - period):
            if all(df['high'].iloc[i] > df['high'].iloc[i-j] for j in range(1, period+1)) and \
               all(df['high'].iloc[i] > df['high'].iloc[i+j] for j in range(1, period+1)):
                df.loc[df.index[i], 'fractals_bearish'] = 1
        
        # Fractales haussières (Bullish)
        df['fractals_bullish'] = 0
        for i in range(period, len(df) - period):
            if all(df['low'].iloc[i] < df['low'].iloc[i-j] for j in range(1, period+1)) and \
               all(df['low'].iloc[i] < df['low'].iloc[i+j] for j in range(1, period+1)):
                df.loc[df.index[i], 'fractals_bullish'] = 1
        
        # Copie les colonnes nécessaires dans le dataframe original
        dataframe['fractals_bearish'] = df['fractals_bearish']
        dataframe['fractals_bullish'] = df['fractals_bullish']
        
        return dataframe 