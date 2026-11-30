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


class FullMax(IStrategy):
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
    condition_minimum_long = IntParameter(1, 10, default=2, space="buy", optimize=True)
    condition_minimum_short = IntParameter(1, 10, default=2, space="sell", optimize=True)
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
        :return: DataFrame with all mandatory indicators for the strategies
        """
        # Indicateurs de base
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        dataframe['macd'] = 0  # declaree pour eviter un KeyError
        dataframe['macdsignal'] = 0  # declaree pour eviter un KeyError
        dataframe['macd'], dataframe['macdsignal'], _ = ta.MACD(dataframe['close'], fastperiod=12, slowperiod=26, signalperiod=9)
        
        # Moyennes mobiles
        dataframe['ema5'] = ta.EMA(dataframe, timeperiod=5)
        dataframe['ema10'] = ta.EMA(dataframe, timeperiod=10)
        dataframe['ema13'] = ta.EMA(dataframe, timeperiod=13)
        dataframe['ema20'] = ta.EMA(dataframe, timeperiod=20)
        dataframe['ema26'] = ta.EMA(dataframe, timeperiod=26)
        dataframe['ema50'] = ta.EMA(dataframe, timeperiod=50)
        dataframe['ema200'] = ta.EMA(dataframe, timeperiod=200)
        dataframe['sma3'] = ta.SMA(dataframe, timeperiod=3)
        dataframe['sma5'] = ta.SMA(dataframe, timeperiod=5)
        dataframe['sma8'] = ta.SMA(dataframe, timeperiod=8)
        dataframe['sma13'] = ta.SMA(dataframe, timeperiod=13)
        
        # TEMA
        dataframe['tema'] = ta.TEMA(dataframe, timeperiod=9)
        
        # Bandes de Bollinger
        bollinger = ta.BBANDS(dataframe['close'], timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        dataframe['bb_upperband'] = bollinger[0]  # upperband is at index 0
        dataframe['bb_middleband'] = bollinger[1]  # middleband is at index 1
        dataframe['bb_lowerband'] = bollinger[2]  # lowerband is at index 2
        
        # Stochastique
        stoch = ta.STOCH(dataframe)
        dataframe['stoch_k'] = stoch['slowk']
        dataframe['stoch_d'] = stoch['slowd']
        
        # ADX et DI
        dataframe['adx'] = ta.ADX(dataframe)
        dataframe['plus_di'] = ta.PLUS_DI(dataframe)
        dataframe['minus_di'] = ta.MINUS_DI(dataframe)
        
        # ATR
        dataframe['atr'] = ta.ATR(dataframe)
        
        # SAR
        dataframe['sar'] = ta.SAR(dataframe)
        
        # VWAP (Volume Weighted Average Price)
        # Replace qtpylib.weighted_average with a custom VWAP calculation
        dataframe['vwap'] = (dataframe['volume'] * (dataframe['high'] + dataframe['low'] + dataframe['close']) / 3).cumsum() / dataframe['volume'].cumsum()
        
        # Ichimoku
        dataframe['tenkan_sen'] = ta.SMA(dataframe['close'], timeperiod=9)
        dataframe['kijun_sen'] = ta.SMA(dataframe['close'], timeperiod=26)
        dataframe['senkou_span_a'] = ((dataframe['tenkan_sen'] + dataframe['kijun_sen']) / 2).shift(26)
        dataframe['senkou_span_b'] = pd.Series(ta.SMA(dataframe['close'], timeperiod=52)).shift(26)
        dataframe['chikou_span'] = dataframe['close'].shift(-26)
        
        # Fisher RSI
        rsi = 0.1 * (dataframe['rsi'] - 50)
        dataframe['fisher_rsi'] = (np.exp(2 * rsi) - 1) / (np.exp(2 * rsi) + 1)
        dataframe['fisher_rsi_norma'] = 50 * (dataframe['fisher_rsi'] + 1)
        
        # Heikin Ashi
        heikinashi = qtpylib.heikinashi(dataframe)
        dataframe['ha_open'] = heikinashi['open']
        dataframe['ha_close'] = heikinashi['close']
        dataframe['ha_high'] = heikinashi['high']
        dataframe['ha_low'] = heikinashi['low']
        dataframe['ha_trend'] = np.where(
            (dataframe['ha_close'] > dataframe['ha_open']) &
            (dataframe['ha_close'].shift(1) > dataframe['ha_open'].shift(1)),
            'bullish',
            np.where(
                (dataframe['ha_close'] < dataframe['ha_open']) &
                (dataframe['ha_close'].shift(1) < dataframe['ha_open'].shift(1)),
                'bearish',
                'neutral'
            )
        )
        
        # Patterns de chandeliers
        dataframe['CDLMORNINGSTAR'] = ta.CDLMORNINGSTAR(dataframe)
        dataframe['CDLPIERCING'] = ta.CDLPIERCING(dataframe)
        dataframe['CDL3WHITESOLDIERS'] = ta.CDL3WHITESOLDIERS(dataframe)
        # Add missing candlestick patterns
        dataframe['CDLHAMMER'] = ta.CDLHAMMER(dataframe)
        dataframe['CDLINVERTEDHAMMER'] = ta.CDLINVERTEDHAMMER(dataframe)
        dataframe['CDLDRAGONFLYDOJI'] = ta.CDLDRAGONFLYDOJI(dataframe)
        
        # --- Indicateurs supplémentaires ---
        # Williams %R
        dataframe['willr'] = ta.WILLR(dataframe)
        
        # Commodity Channel Index (CCI)
        dataframe['cci'] = ta.CCI(dataframe)
        
        # Money Flow Index (MFI)
        dataframe['mfi'] = ta.MFI(dataframe)
        
        # On Balance Volume (OBV)
        dataframe['obv'] = ta.OBV(dataframe)
        
        # Chaikin Money Flow (CMF)
        dataframe['cmf'] = ta.ADOSC(dataframe)
        
        # Aroon Oscillator
        aroon = ta.AROON(dataframe)
        dataframe['aroon_up'] = aroon['aroonup']
        dataframe['aroon_down'] = aroon['aroondown']
        dataframe['aroon_oscillator'] = dataframe['aroon_up'] - dataframe['aroon_down']
        
        # Rate of Change (ROC)
        dataframe['roc'] = ta.ROC(dataframe)
        
        # Momentum
        dataframe['mom'] = ta.MOM(dataframe)
        
        # Ultimate Oscillator
        dataframe['ultosc'] = ta.ULTOSC(dataframe)
        
        # Force Index
        dataframe['force_index'] = ta.MFI(dataframe) * dataframe['volume']
        
        # Price Rate of Change (PROC)
        dataframe['proc'] = (dataframe['close'] - dataframe['close'].shift(10)) / dataframe['close'].shift(10) * 100
        
        # Volume Rate of Change (VROC)
        dataframe['vroc'] = (dataframe['volume'] - dataframe['volume'].shift(10)) / dataframe['volume'].shift(10) * 100
        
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

        # Condition d'entrée 6 : Détection de patterns de chandeliers haussiers
        condition_long_6 = (
            (dataframe["CDLMORNINGSTAR"] > 0) |
            (dataframe["CDLPIERCING"] > 0) |
            (dataframe["CDL3WHITESOLDIERS"] > 0)
        )
        long_conditions.append(condition_long_6)
        long_conditions_names.append("cond_BULLISH_PATTERNS")

        # Condition d'entrée 7 : Volatilité suffisante basée sur ATR
        condition_long_7 = (
            (dataframe['atr'] > dataframe['atr'].rolling(window=20).mean() * 1.2) &  # ATR 20% au-dessus de sa moyenne
            (dataframe['close'] > dataframe['close'].rolling(window=20).mean())  # Prix au-dessus de la moyenne mobile
        )
        long_conditions.append(condition_long_7)
        long_conditions_names.append("cond_ATR_VOLATILITY")

        # Condition d'entrée 8 : Croisement haussier EMA13 / EMA26 avec Stochastique sous 20
        condition_long_8 = (
            (dataframe["ema13"] > dataframe["ema26"]) &
            (dataframe["ema13"].shift(1) <= dataframe["ema26"].shift(1)) &
            (dataframe["stoch_k"] < 20)
        )
        long_conditions.append(condition_long_8)
        long_conditions_names.append("cond_EMA13_EMA26_Stoch_Under20")

        # Condition d'entrée 9 : TEMA croise au-dessus de la bande inférieure de Bollinger avec RSI > 30
        condition_long_9 = (
            (dataframe["tema"] > dataframe["bb_lowerband"]) &
            (dataframe["tema"].shift(1) <= dataframe["bb_lowerband"].shift(1)) &
            (dataframe["rsi"] > 30)
        )
        long_conditions.append(condition_long_9)
        long_conditions_names.append("cond_TEMA_BB_Lower_RSI_Above30")

        # Condition d'entrée 10 : Croisement haussier Tenkan-sen / Kijun-sen avec prix au-dessus du nuage Ichimoku
        condition_long_10 = (
            (dataframe["tenkan_sen"] > dataframe["kijun_sen"]) &
            (dataframe["tenkan_sen"].shift(1) <= dataframe["kijun_sen"].shift(1)) &
            (dataframe["close"] > dataframe["senkou_span_a"]) &
            (dataframe["close"] > dataframe["senkou_span_b"])
        )
        long_conditions.append(condition_long_10)
        long_conditions_names.append("cond_Tenkan_Kijun_Cross_Above_Cloud")

        # Condition d'entrée 11 : RSI croise au-dessus de 50 avec SAR inférieur au prix de clôture
        condition_long_11 = (
            (dataframe["rsi"] > 50) &
            (dataframe["rsi"].shift(1) <= 50) &
            (dataframe["sar"] < dataframe["close"])
        )
        long_conditions.append(condition_long_11)
        long_conditions_names.append("cond_RSI_Above50_SAR_Below_Close")

        # Condition d'entrée 12 : Croisement haussier MACD / Signal avec Stochastique sous 20
        condition_long_12 = (
            (dataframe["macd"] > dataframe["macdsignal"]) &
            (dataframe["macd"].shift(1) <= dataframe["macdsignal"].shift(1)) &
            (dataframe["stoch_k"] < 20)
        )
        long_conditions.append(condition_long_12)
        long_conditions_names.append("cond_MACD_Cross_Stoch_Under20")

        # Condition d'entrée 13 : SAR inférieur au prix de clôture avec chandeliers haussiers consécutifs
        condition_long_13 = (
            (dataframe["sar"] < dataframe["close"]) &
            (dataframe["close"] > dataframe["open"]) &
            (dataframe["close"].shift(1) > dataframe["open"].shift(1))
        )
        long_conditions.append(condition_long_13)
        long_conditions_names.append("cond_SAR_Below_Close_Bullish_Candles")

        # Condition d'entrée 14 : EMA5 croise au-dessus de l'EMA20 avec volume supérieur à la moyenne
        condition_long_14 = (
            (dataframe["ema5"] > dataframe["ema20"]) &
            (dataframe["ema5"].shift(1) <= dataframe["ema20"].shift(1)) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean())
        )
        long_conditions.append(condition_long_14)
        long_conditions_names.append("cond_EMA5_Cross_Volume_Surge")

        # Condition d'entrée 15 : Croisement haussier SMA5 / SMA8 avec RSI entre 40 et 60
        condition_long_15 = (
            (dataframe["sma5"] > dataframe["sma8"]) &
            (dataframe["sma5"].shift(1) <= dataframe["sma8"].shift(1)) &
            (dataframe["rsi"] > 40) &
            (dataframe["rsi"] < 60)
        )
        long_conditions.append(condition_long_15)
        long_conditions_names.append("cond_SMA5_SMA8_Cross_RSI_40_60")

        # Condition d'entrée 16 : Croisement haussier EMA13 / EMA26 avec volume supérieur à la moyenne
        condition_long_16 = (
            (dataframe["ema13"] > dataframe["ema26"]) &
            (dataframe["ema13"].shift(1) <= dataframe["ema26"].shift(1)) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean())
        )
        long_conditions.append(condition_long_16)
        long_conditions_names.append("cond_EMA13_EMA26_Cross_Volume_Surge")

        # Condition d'entrée 17 : Croisement haussier TEMA / EMA50 avec RSI entre 30 et 50
        condition_long_17 = (
            (dataframe["tema"] > dataframe["ema50"]) &
            (dataframe["tema"].shift(1) <= dataframe["ema50"].shift(1)) &
            (dataframe["rsi"] > 30) &
            (dataframe["rsi"] < 50)
        )
        long_conditions.append(condition_long_17)
        long_conditions_names.append("cond_TEMA_EMA50_Cross_RSI_30_50")

        # Condition d'entrée 18 : Tendance forte (ADX > seuil) + Fisher RSI haussier
        condition_long_18 = (
            (dataframe["adx"] > self.buy_adx_strong.value) &
            (dataframe["fisher_rsi_norma"] > dataframe["fisher_rsi_norma"].shift(1)) &
            (dataframe["fisher_rsi_norma"] < self.buy_fisher_upper.value) # Éviter l'extrême surachat
        )
        long_conditions.append(condition_long_18)
        long_conditions_names.append("cond_ADX_Strong_Fisher_Up")

        # Condition d'entrée 19 : Prix croise au-dessus du VWAP
        condition_long_19 = (
            (dataframe["close"] > dataframe["vwap"]) &
            (dataframe["close"].shift(1) <= dataframe["vwap"].shift(1))
        )
        long_conditions.append(condition_long_19)
        long_conditions_names.append("cond_Close_Above_VWAP")

        # Requis pour les longs
        # Requis 1 : Volume supérieur à la moyenne avec un facteur multiplicatif
        required_long_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.5
        long_required.append(required_long_1)
        long_required_names.append("req_VOLUME_SURGE")

        # Requis 2 : Tendance haussière des chandeliers Heikin Ashi
        required_long_2 = (dataframe['ha_trend'] == 'bullish')
        long_required.append(required_long_2)
        long_required_names.append("req_HA_BULLISH")

        # Requis 3 : ATR au-dessus de sa moyenne sur 20 périodes
        required_long_3 = dataframe['atr'] > dataframe['atr'].rolling(window=20).mean()
        long_required.append(required_long_3)
        long_required_names.append("req_ATR_ABOVE_AVG")

        # Requis 4 : Filtre de tendance ADX/DI (Tendance haussière établie)
        required_long_4 = (
            (dataframe['adx'] > self.buy_adx_strong.value) &  # Tendance suffisamment forte
            (dataframe['plus_di'] > dataframe['minus_di'])   # Direction haussière dominante
        )
        long_required.append(required_long_4)
        long_required_names.append("req_ADX_DI_UPTREND")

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
            (dataframe["CDLDRAGONFLYDOJI"] < 0)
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

        # Condition d'entrée 16 : Volatilité suffisante basée sur ATR
        condition_short_16 = (
            (dataframe['atr'] > dataframe['atr'].rolling(window=20).mean() * 1.2) &  # ATR 20% au-dessus de sa moyenne
            (dataframe['close'] < dataframe['close'].rolling(window=20).mean())  # Prix sous la moyenne mobile
        )
        short_conditions.append(condition_short_16)
        short_conditions_names.append("cond_ATR_VOLATILITY")

        # Condition d'entrée 17 : Tendance forte (ADX > seuil) + Fisher RSI baissier
        condition_short_17 = (
            (dataframe["adx"] > self.sell_adx_strong.value) &
            (dataframe["fisher_rsi_norma"] < dataframe["fisher_rsi_norma"].shift(1)) &
            (dataframe["fisher_rsi_norma"] > self.sell_fisher_lower.value) # Éviter l'extrême survente
        )
        short_conditions.append(condition_short_17)
        short_conditions_names.append("cond_ADX_Strong_Fisher_Down")

        # Condition d'entrée 18 : Prix croise en dessous du VWAP
        condition_short_18 = (
            (dataframe["close"] < dataframe["vwap"]) &
            (dataframe["close"].shift(1) >= dataframe["vwap"].shift(1))
        )
        short_conditions.append(condition_short_18)
        short_conditions_names.append("cond_Close_Below_VWAP")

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

        # Requis 5 : ATR au-dessus de sa moyenne sur 20 périodes
        required_short_5 = dataframe['atr'] > dataframe['atr'].rolling(window=20).mean()
        short_required.append(required_short_5)
        short_required_names.append("req_ATR_ABOVE_AVG")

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

        # Compter le nombre de conditions remplies pour les longs
        long_conditions_count = np.sum(long_conditions, axis=0)
        long_required_count = np.sum(long_required, axis=0)

        # Créer les signaux d'entrée
        dataframe.loc[
            (
                # Nombre minimum de conditions standard remplies
                (long_conditions_count >= self.condition_minimum_long.value) &
                # Toutes les conditions requises doivent être remplies
                (long_required_count == len(long_required))
            ),
            'enter_long'] = 1

        # Attribution des tags d'entrée
        dataframe['enter_tag'] = ''
        for i, condition in enumerate(long_conditions):
            dataframe.loc[condition & (dataframe['enter_long'] == 1), 'enter_tag'] += f"{long_conditions_names[i]}|"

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
        # Sortie longue : RSI > 70 (surachat) ou croisement baissier MACD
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

        # Sortie longue : Croisement baissier EMA13 / EMA26
        condition_exit_long_3 = (
            (dataframe["ema13"] < dataframe["ema26"]) &
            (dataframe["ema13"].shift(1) >= dataframe["ema26"].shift(1))
        )
        long_exit_conditions.append(condition_exit_long_3)
        long_exit_conditions_names.append("exit_EMA13_EMA26_Cross")

        # Sortie longue : ADX commence à faiblir (< seuil)
        condition_exit_long_4 = (dataframe["adx"] < self.exit_adx_weak.value)
        long_exit_conditions.append(condition_exit_long_4)
        long_exit_conditions_names.append("exit_ADX_Weak")

        # Conditions immédiates de sortie longue basées sur Heikin Ashi
        long_exit_imediate_1 = (dataframe['ha_trend'] == 'bearish')
        long_exit_imediate.append(long_exit_imediate_1)
        long_exit_imediate_names.append("exit_HA_Bearish")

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

        # Sortie short : ADX commence à faiblir (< seuil)
        condition_exit_short_5 = (dataframe["adx"] < self.exit_adx_weak.value)
        short_exit_conditions.append(condition_exit_short_5)
        short_exit_conditions_names.append("exit_ADX_Weak_Short")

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

 