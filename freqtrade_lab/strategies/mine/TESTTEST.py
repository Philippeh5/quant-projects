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


class TESTTEST(IStrategy):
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
    buy_rsi = IntParameter(10, 30, default=24, space="buy", optimize=True)
    sell_rsi = IntParameter(70, 90, default=87, space="sell", optimize=True)
    # Separate condition minimums for long and short
    condition_minimum_long = IntParameter(1, 10, default=1, space="buy", optimize=True)
    condition_minimum_short = IntParameter(1, 10, default=1, space="sell", optimize=True)
    buy_tema_slope = DecimalParameter(0, 1, default=0.5, space="buy", optimize=True)
    buy_bb_lower = DecimalParameter(0, 1, default=0.5, space="buy", optimize=True)
    # --- Thresholds for new conditions ---
    # ADX thresholds
    buy_adx_strong = IntParameter(20, 40, default=25, space="buy", optimize=True)
    sell_adx_strong = IntParameter(20, 40, default=25, space="sell", optimize=True)
    exit_adx_weak = IntParameter(10, 25, default=20, space="sell", optimize=True)
    # Fisher RSI thresholds
    buy_fisher_upper = IntParameter(70, 95, default=80, space="buy", optimize=True)
    sell_fisher_lower = IntParameter(5, 30, default=20, space="sell", optimize=True)
    # --- End thresholds ---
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

        # ADX (Average Directional Index)
        dataframe['adx'] = ta.ADX(dataframe)
        # Plus Directional Indicator / Movement
        dataframe["plus_di"] = ta.PLUS_DI(dataframe)
        # Minus Directional Indicator / Movement
        dataframe["minus_di"] = ta.MINUS_DI(dataframe)

        # Aroon, Aroon Oscillator
        aroon = ta.AROON(dataframe)
        dataframe["aroonup"] = aroon["aroonup"]
        dataframe["aroondown"] = aroon["aroondown"]
        dataframe["aroonosc"] = ta.AROONOSC(dataframe)

        # Awesome Oscillator
        dataframe["ao"] = qtpylib.awesome_oscillator(dataframe)

        # Keltner Channel (qtpylib)
        keltner = qtpylib.keltner_channel(dataframe)
        dataframe["kc_upperband"] = keltner["upper"]
        dataframe["kc_lowerband"] = keltner["lower"]
        dataframe["kc_middleband"] = keltner["mid"]

        # Ultimate Oscillator
        dataframe["uo"] = ta.ULTOSC(dataframe)

        # Commodity Channel Index: values [Oversold:-100, Overbought:100]
        dataframe["cci"] = ta.CCI(dataframe)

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

        # Fisher RSI
        rsi = 0.1 * (dataframe["rsi"] - 50)
        dataframe["fisher_rsi"] = (np.exp(2 * rsi) - 1) / (np.exp(2 * rsi) + 1)
        dataframe["fisher_rsi_norma"] = 50 * (dataframe["fisher_rsi"] + 1)

        # Stochastic Oscillator
        stoch = pta.stoch(high=dataframe['high'], low=dataframe['low'], close=dataframe['close'], 
                 k=14, d=3)
        dataframe['stoch_k'] = stoch['STOCHk_14_3_3']
        dataframe['stoch_d'] = stoch['STOCHd_14_3_3']

        # Stochastic Fast
        stoch_fast = ta.STOCHF(dataframe)
        dataframe["fastd"] = stoch_fast["fastd"]
        dataframe["fastk"] = stoch_fast["fastk"]

        # Stochastic RSI
        stoch_rsi = ta.STOCHRSI(dataframe)
        dataframe["fastd_rsi"] = stoch_rsi["fastd"]
        dataframe["fastk_rsi"] = stoch_rsi["fastk"]

        # Moving Average Convergence Divergence (MACD)
        macd = ta.MACD(dataframe)
        dataframe["macd"] = macd['macd']
        dataframe["macdsignal"] = macd['macdsignal']
        dataframe["macdhist"] = macd['macdhist']

        # MFI (Money Flow Index)
        dataframe["mfi"] = ta.MFI(dataframe)

        # ROC (Rate of Change)
        dataframe["roc"] = ta.ROC(dataframe)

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
        dataframe["CDLHAMMER"] = ta.CDLHAMMER(dataframe)
        dataframe["CDLINVERTEDHAMMER"] = ta.CDLINVERTEDHAMMER(dataframe)
        dataframe["CDLDRAGONFLYDOJI"] = ta.CDLDRAGONFLYDOJI(dataframe)
        dataframe["CDLPIERCING"] = ta.CDLPIERCING(dataframe) # values [0, 100]
        dataframe["CDLMORNINGSTAR"] = ta.CDLMORNINGSTAR(dataframe) # values [0, 100]
        dataframe["CDL3WHITESOLDIERS"] = ta.CDL3WHITESOLDIERS(dataframe) # values [0, 100]

        # Pattern Recognition - Bearish candlestick patterns
        # ------------------------------------
        dataframe["CDLHANGINGMAN"] = ta.CDLHANGINGMAN(dataframe)
        dataframe["CDLSHOOTINGSTAR"] = ta.CDLSHOOTINGSTAR(dataframe)
        dataframe["CDLGRAVESTONEDOJI"] = ta.CDLGRAVESTONEDOJI(dataframe)
        dataframe["CDLDARKCLOUDCOVER"] = ta.CDLDARKCLOUDCOVER(dataframe)
        dataframe["CDLEVENINGDOJISTAR"] = ta.CDLEVENINGDOJISTAR(dataframe)
        dataframe["CDLEVENINGSTAR"] = ta.CDLEVENINGSTAR(dataframe)

        # Pattern Recognition - Bullish/Bearish candlestick patterns
        # ------------------------------------
        dataframe["CDL3LINESTRIKE"] = ta.CDL3LINESTRIKE(dataframe)
        dataframe["CDLSPINNINGTOP"] = ta.CDLSPINNINGTOP(dataframe)
        dataframe["CDLENGULFING"] = ta.CDLENGULFING(dataframe)
        dataframe["CDLHARAMI"] = ta.CDLHARAMI(dataframe)
        dataframe["CDL3OUTSIDE"] = ta.CDL3OUTSIDE(dataframe)
        dataframe["CDL3INSIDE"] = ta.CDL3INSIDE(dataframe)

        # Cycle Indicator
        # ------------------------------------
        # Hilbert Transform Indicator - SineWave
        hilbert = ta.HT_SINE(dataframe)
        dataframe["htsine"] = hilbert["sine"]
        dataframe["htleadsine"] = hilbert["leadsine"]

        # Chart type
        # ------------------------------------
        # Heikin Ashi Strategy
        heikinashi = qtpylib.heikinashi(dataframe)
        dataframe["ha_open"] = heikinashi["open"]
        dataframe["ha_close"] = heikinashi["close"]
        dataframe["ha_high"] = heikinashi["high"]
        dataframe["ha_low"] = heikinashi["low"]
        dataframe['ha_trend'] = np.where(dataframe['ha_close'] > dataframe['ha_open'], 'bullish', 'bearish')

        # Donchian Channel
        dataframe['dc_upper'] = ta.MAX(dataframe['high'], timeperiod=20)
        dataframe['dc_lower'] = ta.MIN(dataframe['low'], timeperiod=20)
        dataframe['dc_mid'] = (dataframe['dc_upper'] + dataframe['dc_lower']) / 2

        # VWAP (Volume Weighted Average Price) - Approximation simple
        # Note: Le calcul précis du VWAP nécessite des données intraday tick/minute
        # Ceci est une approximation cumulative sur le timeframe de la stratégie
        # Pour un VWAP plus précis, envisagez d'utiliser des librairies spécialisées ou des informatives
        vwap_num = (dataframe['volume'] * (dataframe['high'] + dataframe['low'] + dataframe['close']) / 3).cumsum()
        vwap_den = dataframe['volume'].cumsum()
        dataframe['vwap'] = vwap_num / vwap_den

        # Pivot Points (Calcul simple basé sur la bougie précédente)
        dataframe['pivot'] = (dataframe['high'].shift(1) + dataframe['low'].shift(1) + dataframe['close'].shift(1)) / 3
        dataframe['r1'] = 2 * dataframe['pivot'] - dataframe['low'].shift(1)
        dataframe['s1'] = 2 * dataframe['pivot'] - dataframe['high'].shift(1)
        dataframe['r2'] = dataframe['pivot'] + (dataframe['high'].shift(1) - dataframe['low'].shift(1))
        dataframe['s2'] = dataframe['pivot'] - (dataframe['high'].shift(1) - dataframe['low'].shift(1))
        dataframe['r3'] = dataframe['high'].shift(1) + 2 * (dataframe['pivot'] - dataframe['low'].shift(1))
        dataframe['s3'] = dataframe['low'].shift(1) - 2 * (dataframe['high'].shift(1) - dataframe['pivot'])

        # --- Apply Custom Indicators --- START ---
        dataframe = self.fractals(dataframe)
        dataframe = self.supertrend(dataframe)
        # --- Apply Custom Indicators --- END ---
        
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

        condition_long_1 = (
            (dataframe["rsi"] < self.buy_rsi.value) &  
            (dataframe["macd"] > dataframe["macdsignal"]) &  
            (dataframe["macd"].shift(1) < dataframe["macdsignal"].shift(1))
        )
        long_conditions.append(condition_long_1)
        long_conditions_names.append("cond_RSI_MACD_Cross")

        required_long_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.5
        long_required.append(required_long_1)
        long_required_names.append("req_VOLUME_SURGE")

        immediate_long_1 = (dataframe["ema20"] > dataframe["ema50"]) & \
                           (dataframe["ema20"].shift(1) <= dataframe["ema50"].shift(1))
        long_immediate.append(immediate_long_1)
        long_immediate_names.append("im_EMA20_CROSSES_ABOVE_EMA50")


        short_conditions = []
        short_conditions_names = []
        short_required = []
        short_required_names = []
        short_immediate = []
        short_immediate_names = []

        condition_short_1 = (
            (dataframe["rsi"] > self.sell_rsi.value) &  
            (dataframe["macd"] < dataframe["macdsignal"]) &  
            (dataframe["macd"].shift(1) > dataframe["macdsignal"].shift(1))
        )

        required_short_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.5
        short_required.append(required_short_1)
        short_required_names.append("req_VOLUME_SURGE_Short")

        immediate_short_1 = (dataframe["ema20"] < dataframe["ema50"]) & \
                           (dataframe["ema20"].shift(1) >= dataframe["ema50"].shift(1))
        short_immediate.append(immediate_short_1)
        short_immediate_names.append("im_EMA20_CROSSES_BELOW_EMA50")

        # Compter le nombre de conditions remplies
        long_required_count = np.sum(long_required, axis=0)
        long_condition_count = np.sum(long_conditions, axis=0)
        long_immediate_count = np.sum(long_immediate, axis=0)

        short_required_count = np.sum(short_required, axis=0)
        short_condition_count = np.sum(short_conditions, axis=0)
        short_immediate_count = np.sum(short_immediate, axis=0)

        # Signaux d'entrée avec condition_minimum séparé
        dataframe['enter_long'] = ((long_condition_count >= self.condition_minimum_long.value) & (long_required_count >= 1)) | (long_immediate_count >= 1)
        dataframe['enter_short'] = ((short_condition_count >= self.condition_minimum_short.value) & (short_required_count >= 1)) | (short_immediate_count >= 1)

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

        condition_exit_long_1 = (
            (dataframe["rsi"] > self.sell_rsi.value) |
            (
                (dataframe["macd"] < dataframe["macdsignal"]) &
                (dataframe["macd"].shift(1) >= dataframe["macdsignal"].shift(1))
            )
        )
        long_exit_conditions.append(condition_exit_long_1)
        long_exit_conditions_names.append("exit_RSI_MACD_Down")

        long_exit_imediate_1 = (dataframe['ha_trend'] == 'bearish')
        long_exit_imediate.append(long_exit_imediate_1)
        long_exit_imediate_names.append("exit_HA_Bearish")

        condition_exit_short_1 = (dataframe["rsi"] < 30) & \
                           (dataframe["macd"] > dataframe["macdsignal"])
        short_exit_conditions.append(condition_exit_short_1)
        short_exit_conditions_names.append("RSI_MACD_UP")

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
            dataframe.loc[condition & (dataframe['exit_long'] == 1), 'exit_tag'] += f"{long_exit_conditions_names[i]}|"
        
        # Tags pour les sorties short
        for i, condition in enumerate(short_exit_conditions):
            dataframe.loc[condition & (dataframe['exit_short'] == 1), 'exit_tag'] += f"{short_exit_conditions_names[i]}|"

        # Supprimer le dernier '|' du tag
        dataframe['exit_tag'] = dataframe['exit_tag'].str.rstrip('|')

        return dataframe
    

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        # Commenter la logique existante pour éviter les conflits potentiels
        # ticker = self.dp.ticker(pair)
        # if ticker:
        #     last_price = ticker['last']

        # # Exemple simple : stop si le prix chute trop
        # if last_price < trade.open_rate * 0.98:
        #     return "stop_loss_ticker"

        # # Exemple : take profit agressif
        # if last_price > trade.open_rate * 1.03:
        #     return "take_profit_ticker"

        return None  # Ne sort pas

    # --- Custom Indicator Functions --- START ---
    def fractals(self, dataframe: DataFrame) -> DataFrame:
        """Détecte les fractals haussiers et baissiers"""
        # Assure que l'index est un RangeIndex pour éviter les problèmes avec iloc
        dataframe = dataframe.reset_index(drop=True)

        # Initialise les colonnes
        dataframe['fractals_high'] = False
        dataframe['fractals_low'] = False

        # On a besoin d'au moins 5 périodes pour détecter un fractal
        if len(dataframe) < 5:
            return dataframe

        for i in range(2, len(dataframe) - 2):
            # Fractals High (le point haut est le plus haut des 5 bougies)
            is_high = (
                (dataframe['high'].iloc[i] > dataframe['high'].iloc[i-1]) &
                (dataframe['high'].iloc[i] > dataframe['high'].iloc[i-2]) &
                (dataframe['high'].iloc[i] > dataframe['high'].iloc[i+1]) &
                (dataframe['high'].iloc[i] > dataframe['high'].iloc[i+2])
            )
            dataframe.loc[i, 'fractals_high'] = is_high

            # Fractals Low (le point bas est le plus bas des 5 bougies)
            is_low = (
                (dataframe['low'].iloc[i] < dataframe['low'].iloc[i-1]) &
                (dataframe['low'].iloc[i] < dataframe['low'].iloc[i-2]) &
                (dataframe['low'].iloc[i] < dataframe['low'].iloc[i+1]) &
                (dataframe['low'].iloc[i] < dataframe['low'].iloc[i+2])
            )
            dataframe.loc[i, 'fractals_low'] = is_low

        return dataframe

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

    # --- Custom Indicator Functions --- END ---

 

