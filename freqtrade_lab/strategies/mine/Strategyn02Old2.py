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


class Strategyn02Old2(IStrategy):
    """
    This is a strategy template to get you started.
    More information in https://www.freqtrade.io/en/latest/strategy-customization/

    You can:
        :return: a Dataframe with all mandatory indicators for the strategies
    - Rename the class name (Do not forget to update class_name)
    - Add any methods you want to build your strategy
    - Add any lib you need to build your strategy

    You must keep:
    - the lib in the section "Do not remove these libs"
    - the methods: populate_indicators, populate_entry_trend, populate_exit_trend
    You should keep:
    - timeframe, minimal_roi, stoploss, trailing_*
    """
    # Strategy interface version - allow new iterations of the strategy interface.
    # Check the documentation or the Sample strategy to get the latest version.
    INTERFACE_VERSION = 3

    # Optimal timeframe for the strategy.
    timeframe_opt = CategoricalParameter(["1m", "5m", "15m", "30m", "1h", "4h"], default="1m", space="buy", optimize=True)
    timeframe = timeframe_opt.value

    # Can this strategy go short?
    can_short_opt = BooleanParameter(default=True, space="buy", optimize=True)
    can_short: bool = can_short_opt.value

    # Minimal ROI designed for the strategy.
    # This attribute will be overridden if the config file contains "minimal_roi".
    minimal_roi_0 = DecimalParameter(0.01, 0.10, default=0.057, decimals=3, space="roi", optimize=True)
    minimal_roi_12 = DecimalParameter(0.01, 0.05, default=0.03, decimals=3, space="roi", optimize=True)
    minimal_roi_33 = DecimalParameter(0.005, 0.02, default=0.009, decimals=3, space="roi", optimize=True)
    minimal_roi_90 = DecimalParameter(0.0, 0.01, default=0.0, decimals=3, space="roi", optimize=True)
    
    minimal_roi = {
        "0": minimal_roi_0.value,
        "12": minimal_roi_12.value,
        "33": minimal_roi_33.value,
        "90": minimal_roi_90.value
    }

    # Optimal stoploss designed for the strategy.
    # This attribute will be overridden if the config file contains "stoploss".
    stoploss_opt = DecimalParameter(-0.10, -0.02, default=-0.08, decimals=3, space="stoploss", optimize=True)
    stoploss = stoploss_opt.value
    startup_candle_count_calculate = IntParameter(1, 50, default=22, space="buy")
    
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.startup_candle_count = self.startup_candle_count_calculate.value
        

    # Trailing stoploss
    trailing_stop_opt = BooleanParameter(default=True, space="stoploss", optimize=True)
    trailing_stop = trailing_stop_opt.value
    trailing_stop_positive = 0.005  # Commence à suivre après 1% de profit
    trailing_stop_positive_offset = 0.01  # Garde 2% de marge
    trailing_only_offset_is_reached = True  # N'active qu'une fois l'offset atteint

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
    buy_rsi = IntParameter(10, 30, default=24, space="buy")
    sell_rsi = IntParameter(70, 90, default=87, space="sell")# Optional order type mapping.
    condition_minimum = IntParameter(1, 8, default=1, space="buy")
    buy_tema_slope = DecimalParameter(0, 1, default=0.5, space="buy")
    buy_bb_lower = DecimalParameter(0, 1, default=0.5, space="buy")
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False
    }
    condition_minimum = IntParameter(1, 8, default=1, space="buy")
    stoploss_opt = DecimalParameter(-0.10, -0.02, default=-0.08, decimals=3, space="stoploss", optimize=True)
    startup_candle_count_calculate = IntParameter(1, 50, default=22, space="buy")

    @property
    def plot_config(self):
        return {
            # Main plot indicators (Moving averages, ...)
            "main_plot": {
                "tema": {},
                "sar": {"color": "white"},
            },
            "subplots": {
                # Subplots - each dict defines one additional plot
                "MACD": {
                    "macd": {"color": "blue"},
                    "macdsignal": {"color": "orange"},
                },
                "RSI": {
                    "rsi": {"color": "red"},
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
        stake_amount = total_capital * 0.20
    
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
        return 10.0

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

        # Momentum Indicators
        # ------------------------------------
        # Average True Range (ATR)
        dataframe['atr'] = ta.ATR(dataframe)

        # Ichimoku Indicator
        ichimoku_full = pta.ichimoku(high=dataframe['high'], low=dataframe['low'], close=dataframe['close'])
        ichimoku, senkou_spans = ichimoku_full
        # Extraction des différentes lignes Ichimoku
        dataframe['tenkan_sen'] = ichimoku['ITS_9']        # Tenkan-sen
        dataframe['kijun_sen'] = ichimoku['IKS_26']        # Kijun-sen
        dataframe['senkou_span_a'] = ichimoku['ISA_9']     # Senkou Span A
        dataframe['senkou_span_b'] = ichimoku['ISB_26']    # Senkou Span B
        dataframe['chikou_span'] = ichimoku['ICS_26']      # Chikou Span

        # Relative Strength Index (RSI)
        dataframe['rsi'] = ta.RSI(dataframe)

        # Stochastic Oscillator
        stoch = pta.stoch(high=dataframe['high'], low=dataframe['low'], close=dataframe['close'], 
                 k=14, d=3)
        dataframe['stoch_k'] = stoch['STOCHk_14_3_3']
        dataframe['stoch_d'] = stoch['STOCHd_14_3_3']

        # Moving Average Convergence Divergence (MACD)
        macd = ta.MACD(dataframe)
        dataframe["macd"] = macd['macd']
        dataframe["macdsignal"] = macd['macdsignal']
        dataframe["macdhist"] = macd['macdhist']

        # Parabolic SAR
        dataframe['sar'] = ta.SAR(dataframe)

        # Overlap Studies
        # ------------------------------------

        # Bollinger Bands
        bollinger = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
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

        # EMA - Exponential Moving Average
        dataframe["ema3"] = ta.EMA(dataframe, timeperiod=3)
        dataframe["ema5"] = ta.EMA(dataframe, timeperiod=5)
        dataframe["ema8"] = ta.EMA(dataframe, timeperiod=8)
        dataframe["ema9"] = ta.EMA(dataframe, timeperiod=9)
        dataframe["ema10"] = ta.EMA(dataframe, timeperiod=10)
        dataframe["ema13"] = ta.EMA(dataframe, timeperiod=13)
        dataframe["ema20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["ema21"] = ta.EMA(dataframe, timeperiod=21)
        dataframe["ema26"] = ta.EMA(dataframe, timeperiod=26)
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        dataframe["ema200"] = ta.EMA(dataframe, timeperiod=200)

        # # SMA - Simple Moving Average
        dataframe["sma3"] = ta.SMA(dataframe, timeperiod=3)
        dataframe["sma5"] = ta.SMA(dataframe, timeperiod=5)
        dataframe["sma8"] = ta.SMA(dataframe, timeperiod=8)
        dataframe["sma10"] = ta.SMA(dataframe, timeperiod=10)
        dataframe["sma13"] = ta.SMA(dataframe, timeperiod=13)
        dataframe["sma20"] = ta.SMA(dataframe, timeperiod=20)
        dataframe["sma50"] = ta.SMA(dataframe, timeperiod=50)
        dataframe["sma100"] = ta.SMA(dataframe, timeperiod=100)

        # TEMA - Triple Exponential Moving Average
        dataframe["tema"] = ta.TEMA(dataframe, timeperiod=9)

        # Pattern Recognition - Bullish candlestick patterns
        # ------------------------------------
        # Hammer: values [0, 100]
        dataframe["CDLHAMMER"] = ta.CDLHAMMER(dataframe)
        # Inverted Hammer: values [0, 100]
        dataframe["CDLINVERTEDHAMMER"] = ta.CDLINVERTEDHAMMER(dataframe)
        # Dragonfly Doji: values [0, 100]
        dataframe["CDLDRAGONFLYDOJI"] = ta.CDLDRAGONFLYDOJI(dataframe)
        # Piercing Line: values [0, 100]
        dataframe["CDLPIERCING"] = ta.CDLPIERCING(dataframe) # values [0, 100]
        # Morningstar: values [0, 100]
        dataframe["CDLMORNINGSTAR"] = ta.CDLMORNINGSTAR(dataframe) # values [0, 100]
        # Three White Soldiers: values [0, 100]
        dataframe["CDL3WHITESOLDIERS"] = ta.CDL3WHITESOLDIERS(dataframe) # values [0, 100]


        # Chart type
        # ------------------------------------
        # Heikin Ashi Strategy
        heikinashi = qtpylib.heikinashi(dataframe)
        dataframe["ha_open"] = heikinashi["open"]
        dataframe["ha_close"] = heikinashi["close"]
        dataframe["ha_high"] = heikinashi["high"]
        dataframe["ha_low"] = heikinashi["low"]
        dataframe['ha_trend'] = np.where(dataframe['ha_close'] > dataframe['ha_open'], 'bullish', 'bearish')


        
        # Retrieve best bid and best ask from the orderbook
        # ------------------------------------
        """
        # first check if dataprovider is available
        if self.dp:
            if self.dp.runmode.value in ("live", "dry_run"):
                ob = self.dp.orderbook(metadata["pair"], 1)
                dataframe["best_bid"] = ob["bids"][0][0]
                dataframe["best_ask"] = ob["asks"][0][0]
        """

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

        # ===== CONDITIONS LONG =====
        # Condition d'entrée 1 : RSI < 30 (survente) et croisement haussier du MACD 
        condition_long_1 = (
            (dataframe["rsi"] < self.buy_rsi.value) &  
            (dataframe["macd"] > dataframe["macdsignal"]) &  
            (dataframe["macd"].shift(1) < dataframe["macdsignal"].shift(1))
        )
        long_conditions.append(condition_long_1)
        long_conditions_names.append("cond_RSI_MACD_Cross")

        # Condition d'entrée 2 : TEMA <= Bollinger Bands Middle et TEMA en hausse
        condition_long_2 = (dataframe["tema"] <= dataframe["bb_middleband"]) & \
                           (dataframe["tema"] > dataframe["tema"].shift(1))
        long_conditions.append(condition_long_2)
        long_conditions_names.append("cond_TEMA_BB_UP")

        # Condition d'entrée 3 : EMA20 > EMA200 et EMA20 croissante par rapport à EMA50
        condition_long_3 = (dataframe["ema20"] >= dataframe["ema200"]) & \
                           (dataframe["ema20"] >= dataframe["ema50"])
        long_conditions.append(condition_long_3)
        long_conditions_names.append("cond_EMA20_EMA50")

        # Condition d'entrée 4 : Croisement haussier EMA20 par rapport à EMA50
        condition_long_4 = (dataframe['ema20'] > dataframe['ema50']) & \
                           (dataframe['ema20'].shift(1) <= dataframe['ema50'].shift(1))
        long_conditions.append(condition_long_4)
        long_conditions_names.append("cond_EMA_CROSS")

        # Condition d'entrée 5 : Le prix dépasse la bande moyenne de Bollinger avec RSI en zone de force haussière (RSI > 50)
        condition_long_5 = (dataframe["close"] > dataframe["bb_middleband"]) & \
                           (dataframe["rsi"] > 50)
        long_conditions.append(condition_long_5)
        long_conditions_names.append("cond_CLOSE_ABOVE_BB_MIDDLE_RSI_BULLISH")

        # Requis pour les longs
        # Requis 1 : Volume supérieur à la moyenne avec un facteur multiplicatif
        required_long_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.5
        long_required.append(required_long_1)
        long_required_names.append("req_VOLUME_SURGE")

        # Requis 2 : Tendance haussière des chandeliers Heikin Ashi
        required_long_2 = (dataframe['ha_trend'] == 'bullish')
        long_required.append(required_long_2)
        long_required_names.append("req_HA_BULLISH")

        # Conditions immédiates pour les longs
        # Immédiat 1 : EMA20 croise au-dessus de l'EMA50
        immediate_long_1 = (dataframe["ema20"] > dataframe["ema50"]) & \
                           (dataframe["ema20"].shift(1) <= dataframe["ema50"].shift(1))
        long_immediate.append(immediate_long_1)
        long_immediate_names.append("im_EMA20_CROSSES_ABOVE_EMA50")

        # Initialisation des listes de conditions pour les shorts
        short_conditions = []
        short_conditions_names = []
        short_required = []
        short_required_names = []
        short_immediate = []
        short_immediate_names = []

        # ===== CONDITIONS SHORT =====
        # Condition d'entrée 1 : RSI > 70 (surachat) et croisement baissier du MACD 
        condition_short_1 = (
            (dataframe["rsi"] > self.sell_rsi.value) &  
            (dataframe["macd"] < dataframe["macdsignal"]) &  
            (dataframe["macd"].shift(1) > dataframe["macdsignal"].shift(1))
        )
        short_conditions.append(condition_short_1)
        short_conditions_names.append("cond_RSI_MACD_Cross_Short")

        # Condition d'entrée 2 : TEMA >= Bollinger Bands Upper et TEMA en baisse
        condition_short_2 = (dataframe["tema"] >= dataframe["bb_upperband"]) & \
                           (dataframe["tema"] < dataframe["tema"].shift(1))
        short_conditions.append(condition_short_2)
        short_conditions_names.append("cond_TEMA_BB_DOWN")

        # Condition d'entrée 3 : EMA20 < EMA200 et EMA20 décroissante par rapport à EMA50
        condition_short_3 = (dataframe["ema20"] <= dataframe["ema200"]) & \
                           (dataframe["ema20"] <= dataframe["ema50"])
        short_conditions.append(condition_short_3)
        short_conditions_names.append("cond_EMA20_EMA50_Short")

        # Condition d'entrée 4 : Croisement baissier EMA20 par rapport à EMA50
        condition_short_4 = (dataframe['ema20'] < dataframe['ema50']) & \
                           (dataframe['ema20'].shift(1) >= dataframe['ema50'].shift(1))
        short_conditions.append(condition_short_4)
        short_conditions_names.append("cond_EMA_CROSS_Short")

        # Condition d'entrée 5 : Le prix passe sous la bande moyenne de Bollinger avec RSI en zone de faiblesse (RSI < 50)
        condition_short_5 = (dataframe["close"] < dataframe["bb_middleband"]) & \
                           (dataframe["rsi"] < 50)
        short_conditions.append(condition_short_5)
        short_conditions_names.append("cond_CLOSE_BELOW_BB_MIDDLE_RSI_BEARISH")

        # Condition d'entrée 6 : Détection de patterns de chandeliers baissiers
        condition_short_6 = (
            (dataframe["CDLHAMMER"] < 0) |
            (dataframe["CDLINVERTEDHAMMER"] < 0) |
            (dataframe["CDLDRAGONFLYDOJI"] < 0) |
            (dataframe["CDLPIERCING"] < 0) |
            (dataframe["CDLMORNINGSTAR"] < 0) |
            (dataframe["CDL3WHITESOLDIERS"] < 0)
        )
        short_conditions.append(condition_short_6)
        short_conditions_names.append("cond_BEARISH_PATTERNS")

        # Condition d'entrée 7 : EMA13 croise sous EMA26, oscillateur stochastique > 80 (surachat)
        condition_short_7 = (
            (dataframe["ema13"] < dataframe["ema26"]) &
            (dataframe["ema13"].shift(1) > dataframe["ema26"].shift(1)) &
            (dataframe["stoch_k"] > 80)
        )
        short_conditions.append(condition_short_7)
        short_conditions_names.append("cond_EMA_Stochastic_Cross_Short")

        # Condition d'entrée 8 : Alignement baissier des rubans SMA 5, 8, 13
        condition_short_8 = (
            (dataframe["sma5"] < dataframe["sma8"]) &
            (dataframe["sma8"] < dataframe["sma13"]) &
            (dataframe["sma5"].shift(1) > dataframe["sma8"].shift(1))
        )
        short_conditions.append(condition_short_8)
        short_conditions_names.append("cond_SMA_Ribbon_Short")

        # Condition d'entrée 9 : Le prix touche la bande supérieure de Bollinger avec RSI > 70
        condition_short_9 = (
            (dataframe["close"] > dataframe["bb_upperband"]) &
            (dataframe["rsi"] > 70)
        )
        short_conditions.append(condition_short_9)
        short_conditions_names.append("cond_Bollinger_Upperband_Short")

        # Condition d'entrée 10 : Croisement baissier Tenkan-sen et Kijun-sen, prix sous le nuage Ichimoku
        condition_short_10 = (
            (dataframe['tenkan_sen'] < dataframe['kijun_sen']) &
            (dataframe['tenkan_sen'].shift(1) > dataframe['kijun_sen'].shift(1)) &
            (dataframe['close'] < dataframe['senkou_span_a']) &
            (dataframe['close'] < dataframe['senkou_span_b'])
        )
        short_conditions.append(condition_short_10)
        short_conditions_names.append("cond_Ichimoku_Tenkan_Kijun_Cross_Short")

        # Condition d'entrée 11 : RSI en zone de surachat (RSI > 70) et TEMA en tendance baissière
        condition_short_11 = (dataframe["rsi"] > 70) & (dataframe["tema"] < dataframe["tema"].shift(1))
        short_conditions.append(condition_short_11)
        short_conditions_names.append("cond_RSI_TEMA_DOWN")

        # Condition d'entrée 12 : EMA20 sous l'EMA200 et SAR supérieur au prix de clôture
        condition_short_12 = (dataframe["ema20"] < dataframe["ema200"]) & (dataframe["sar"] > dataframe["close"])
        short_conditions.append(condition_short_12)
        short_conditions_names.append("cond_EMA20_SAR_DOWN")

        # Condition d'entrée 13 : Croisement baissier du MACD et stochastique en zone de surachat (Stochastique K > 70)
        condition_short_13 = (dataframe["macd"] < dataframe["macdsignal"]) & (dataframe["stoch_k"] > 70)
        short_conditions.append(condition_short_13)
        short_conditions_names.append("cond_MACD_Stoch_Cross_Short")

        # Condition d'entrée 14 : Le prix clôture sous la bande supérieure des Bollinger et sous l'EMA10
        condition_short_14 = (dataframe["close"] > dataframe["bb_upperband"]) & (dataframe["close"] < dataframe["ema10"])
        short_conditions.append(condition_short_14)
        short_conditions_names.append("cond_BB_Upper_Below_EMA10")

        # Condition d'entrée 15 : Tendance baissière Heikin Ashi et SAR supérieur au prix de clôture
        condition_short_15 = (dataframe["ha_trend"] == 'bearish') & (dataframe["sar"] > dataframe["close"])
        short_conditions.append(condition_short_15)
        short_conditions_names.append("cond_HA_SAR_BEARISH")

        # Requis pour les shorts
        # Requis 1 : Volume supérieur à la moyenne avec un facteur multiplicatif
        required_short_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.5
        short_required.append(required_short_1)
        short_required_names.append("req_VOLUME_SURGE_Short")

        # Requis 2 : Tendance baissière des chandeliers Heikin Ashi
        required_short_2 = (dataframe['ha_trend'] == 'bearish')
        short_required.append(required_short_2)
        short_required_names.append("req_HA_BEARISH")

        # Requis 3 : Volume supérieur à 1,2 fois la moyenne sur 20 périodes et EMA5 < EMA20
        required_short_3 = (dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.2) & \
                          (dataframe["ema5"] < dataframe["ema20"])
        short_required.append(required_short_3)
        short_required_names.append("req_VOLUME_EMA5_EMA20_Short")

        # Requis 4 : Oscillateur stochastique sous 80 avec tendance baissière Heikin Ashi
        required_short_4 = (dataframe["stoch_k"] < 80) & (dataframe["stoch_d"] < 80) & (dataframe["ha_trend"] == 'bearish')
        short_required.append(required_short_4)
        short_required_names.append("req_STOCH_HA_BEARISH")

        # Conditions immédiates pour les shorts
        # Immédiat 1 : EMA20 croise en dessous de l'EMA50
        immediate_short_1 = (dataframe["ema20"] < dataframe["ema50"]) & \
                           (dataframe["ema20"].shift(1) >= dataframe["ema50"].shift(1))
        short_immediate.append(immediate_short_1)
        short_immediate_names.append("im_EMA20_CROSSES_BELOW_EMA50")

        # Condition immédiate 2 : RSI inférieur à 50, EMA10 croise en dessous de l'EMA20
        immediate_short_2 = (dataframe["rsi"] < 50) & (dataframe["ema10"] < dataframe["ema20"]) & \
                           (dataframe["ema10"].shift(1) >= dataframe["ema20"].shift(1))
        short_immediate.append(immediate_short_2)
        short_immediate_names.append("im_RSI_EMA10_CROSS_Short")

        # Condition immédiate 3 : Croisement baissier MACD avec volume au-dessus de la moyenne sur 20 périodes
        immediate_short_3 = (dataframe["macd"] < dataframe["macdsignal"]) & \
                           (dataframe['volume'] > dataframe['volume'].rolling(window=20).mean())
        short_immediate.append(immediate_short_3)
        short_immediate_names.append("im_MACD_VOLUME_CROSS_Short")

        # Compter le nombre de conditions remplies
        long_required_count = np.sum(long_required, axis=0)
        long_condition_count = np.sum(long_conditions, axis=0)
        long_immediate_count = np.sum(long_immediate, axis=0)

        short_required_count = np.sum(short_required, axis=0)
        short_condition_count = np.sum(short_conditions, axis=0)
        short_immediate_count = np.sum(short_immediate, axis=0)

        # Signaux d'entrée
        dataframe['enter_long'] = ((long_condition_count >= 2) & (long_required_count >= 1)) | (long_immediate_count >= 1)
        dataframe['enter_short'] = ((short_condition_count >= 2) & (short_required_count >= 1)) | (short_immediate_count >= 1)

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
        # ... existing long exit conditions ...

        # ===== CONDITIONS DE SORTIE SHORT =====
        # Sortie short : RSI < 30 (survente) ou croisement haussier du MACD
        condition_exit_short_1 = (dataframe["rsi"] < 30) & \
                           (dataframe["macd"] > dataframe["macdsignal"])
        short_exit_conditions.append(condition_exit_short_1)
        short_exit_conditions_names.append("RSI_MACD_UP")

        # Sortie short basée sur les bandes de Bollinger
        condition_exit_short_2 = (dataframe["close"] < dataframe["bb_lowerband"])
        short_exit_conditions.append(condition_exit_short_2)
        short_exit_conditions_names.append("CLOSE_BELOW_BB_LOWER")

        # Sortie short basée sur l'EMA
        condition_exit_short_3 = (dataframe["sma3"] > dataframe["ema20"]) & \
                      (dataframe["ema20"] >= dataframe["ema50"].shift(1))
        short_exit_conditions.append(condition_exit_short_3)
        short_exit_conditions_names.append("PRICE_ABOVE_EMA20")

        # Take profit pour les shorts basé sur l'ATR
        condition_exit_short_4 = dataframe['close'] <= dataframe['open'] * (1 - (dataframe['atr'] * 2))
        short_exit_conditions.append(condition_exit_short_4)
        short_exit_conditions_names.append("TAKE_PROFIT_ATR_SHORT")

        # Trailing stop pour les shorts
        condition_exit_short_5 = dataframe['close'] > dataframe['close'].rolling(window=10).min() * 1.05
        short_exit_conditions.append(condition_exit_short_5)
        short_exit_conditions_names.append("TRAILING_STOP_SHORT")

        # Sortie short : Stochastique < 20 (situation de survente)
        condition_exit_short_6 = (dataframe["stoch_k"] < 20)
        short_exit_conditions.append(condition_exit_short_6)
        short_exit_conditions_names.append("Stochastic_Oversold")

        # Sortie short : Croisement haussier des SMA
        condition_exit_short_7 = (dataframe["sma5"] > dataframe["sma8"])
        short_exit_conditions.append(condition_exit_short_7)
        short_exit_conditions_names.append("SMA_Cross_Exit_Short")

        # Sortie short : Prix touche la bande inférieure de Bollinger
        condition_exit_short_8 = (dataframe["close"] < dataframe["bb_lowerband"])
        short_exit_conditions.append(condition_exit_short_8)
        short_exit_conditions_names.append("Bollinger_Lowerband_Exit_Short")

        # Sortie short : Conditions Ichimoku inversées
        condition_exit_short_9 = (
            (dataframe['chikou_span'] > dataframe['close']) |
            (dataframe['tenkan_sen'] > dataframe['kijun_sen'])
        )
        short_exit_conditions.append(condition_exit_short_9)
        short_exit_conditions_names.append("Ichimoku_Exit_Short")

        # Conditions immédiates de sortie short basées sur Heikin Ashi
        short_exit_imediate_1 = (dataframe['ha_trend'] == 'bullish')
        short_exit_imediate.append(short_exit_imediate_1)
        short_exit_imediate_names.append("HA_Bullish_Exit_Short")

        # Compter le nombre de conditions remplies
        long_exit_imediate_count = np.sum(long_exit_imediate, axis=0)
        long_exit_conditions_count = np.sum(long_exit_conditions, axis=0)
        
        short_exit_imediate_count = np.sum(short_exit_imediate, axis=0)
        short_exit_conditions_count = np.sum(short_exit_conditions, axis=0)

        # Créer les signaux de sortie
        dataframe['exit_long'] = (long_exit_conditions_count >= 1) | (long_exit_imediate_count >= 1)
        dataframe['exit_short'] = (short_exit_conditions_count >= 1) | (short_exit_imediate_count >= 1)

        # Attribution des tags de sortie
        dataframe['exit_tag'] = ''
        
        # Tags pour les sorties long
        for i, condition in enumerate(long_exit_conditions):
            dataframe.loc[condition & (dataframe['exit_long'] == 1), 'exit_tag'] += f"L_{long_exit_conditions_names[i]}|"
        for i, condition in enumerate(long_exit_imediate):
             dataframe.loc[condition & (dataframe['exit_long'] == 1), 'exit_tag'] += f"L_IM_{long_exit_imediate_names[i]}|"
        
        # Tags pour les sorties short
        for i, condition in enumerate(short_exit_conditions):
            dataframe.loc[condition & (dataframe['exit_short'] == 1), 'exit_tag'] += f"S_{short_exit_conditions_names[i]}|"
        for i, condition in enumerate(short_exit_imediate):
             dataframe.loc[condition & (dataframe['exit_short'] == 1), 'exit_tag'] += f"S_IM_{short_exit_imediate_names[i]}|"

        # Supprimer le dernier '|' du tag
        dataframe['exit_tag'] = dataframe['exit_tag'].str.rstrip('|')

        return dataframe

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                current_rate: float, current_profit: float, **kwargs) -> Optional[str]:

        ticker = self.dp.ticker(pair)
        if ticker and 'last' in ticker:
            last_price = ticker['last']

        # Exemple simple : stop si le prix chute trop
        if last_price < trade.open_rate * 0.98:
            return "stop_loss_ticker"

        # Exemple : take profit agressif
        if last_price > trade.open_rate * 1.03:
            return "take_profit_ticker"

        return None  # Ne sort pas

 