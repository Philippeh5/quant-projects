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


class AroonMACD2(IStrategy):
    condition_minimum_long = IntParameter(1, 100, default=30, space="buy", optimize=False)
    condition_minimum_short = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_adx_strong = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_aroon_down_min = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_cci_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_cmf_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_fisher_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_mfi_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_mom_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_obv_ma_period = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_roc_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_rsi_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_ultosc_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    short_willr_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_adx_strong = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_aroon_up_min = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_cci_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_cmf_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_fisher_upper = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_mfi_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_mom_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_obv_ma_period = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_required_min = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_roc_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_rsi = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_ultosc_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    buy_willr_lower = IntParameter(1, 100, default=30, space="buy", optimize=False)
    sell_aroon_down_min = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_cci_upper = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_cmf_upper = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_condition_minimum_long = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_condition_minimum_short = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_mfi_upper = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_mom_upper = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_obv_ma_period = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_required_min = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_roc_upper = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_rsi = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_ultosc_upper = IntParameter(1, 100, default=30, space="sell", optimize=False)
    sell_willr_upper = IntParameter(1, 100, default=30, space="sell", optimize=False)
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
    stoploss_opt = DecimalParameter(-0.6, -0.1, default=-0.1, decimals=3, space="stoploss", optimize=True)
    stoploss = stoploss_opt.value
    startup_candle_count_calculate = IntParameter(1, 50, default=22, space="buy")
    
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.startup_candle_count = self.startup_candle_count_calculate.value
        # Fix trailing stop parameters
        self.trailing_stop = self.trailing_stop_opt.value
        self.trailing_stop_positive = self.trailing_stop_positive.value
        self.trailing_stop_positive_offset = self.trailing_stop_positive_offset.value

    # Trailing stoploss
    trailing_stop_opt = BooleanParameter(default=True, space="trailing", optimize=True)
    trailing_stop = trailing_stop_opt.value
    trailing_stop_positive = DecimalParameter(0.001, 0.02, default=0.005, decimals=3, space="trailing", optimize=True)
    trailing_stop_positive_offset = DecimalParameter(0.002, 0.03, default=0.01, decimals=3, space="trailing", optimize=True)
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

    # Aroon parameters
    aroon_period = IntParameter(10, 30, default=14, space="buy", optimize=True)
    aroon_crossover_window = IntParameter(1, 5, default=2, space="buy", optimize=True)
    
    # MACD parameters
    macd_fast_length = IntParameter(8, 16, default=12, space="buy", optimize=True)
    macd_slow_length = IntParameter(20, 35, default=26, space="buy", optimize=True)
    macd_signal_length = IntParameter(5, 15, default=9, space="buy", optimize=True)
    macd_crossover_window = IntParameter(1, 5, default=2, space="buy", optimize=True)
    
    # ATR and Risk management parameters
    atr_period = IntParameter(10, 20, default=14, space="sell", optimize=True)
    atr_multiplier = DecimalParameter(1.0, 4.0, default=2.5, decimals=1, space="sell", optimize=True)
    risk_reward_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell", optimize=True)
    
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
            # Main plot indicators
            "main_plot": {},
            "subplots": {
                # Aroon subplot
                "Aroon": {
                    "aroon_up": {"color": "orange"},
                    "aroon_down": {"color": "blue"},
                    "aroon_oscillator": {"color": "purple"}
                },
                # MACD subplot
                "MACD": {
                    "macd": {"color": "blue"},
                    "macdsignal": {"color": "orange"},
                    "macdhist": {"type": "bar", "color": "grey"}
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

        # Relative Strength Index (RSI)
        dataframe['rsi'] = ta.RSI(dataframe)

        # Commodity Channel Index (CCI)
        dataframe['cci'] = ta.CCI(dataframe)

        # Money Flow Index (MFI)
        dataframe['mfi'] = ta.MFI(dataframe)

        # On-Balance Volume (OBV)
        dataframe['obv'] = ta.OBV(dataframe['close'], dataframe['volume'])

        # Williams %R
        dataframe['willr'] = ta.WILLR(dataframe)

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
        dataframe["ema5"] = ta.EMA(dataframe, timeperiod=5)
        dataframe["ema10"] = ta.EMA(dataframe, timeperiod=10)
        dataframe["ema13"] = ta.EMA(dataframe, timeperiod=13)
        dataframe["ema20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["ema26"] = ta.EMA(dataframe, timeperiod=26)
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        dataframe['sma3'] = ta.SMA(dataframe, timeperiod=3)
        dataframe['sma5'] = ta.SMA(dataframe, timeperiod=5)
        dataframe['sma8'] = ta.SMA(dataframe, timeperiod=8)
        
        # TEMA - Triple Exponential Moving Average
        dataframe["tema"] = ta.TEMA(dataframe, timeperiod=20)
        
        # Chart type
        # ------------------------------------
        # Heikin Ashi Strategy
        heikinashi = qtpylib.heikinashi(dataframe)
        dataframe["ha_open"] = heikinashi["open"]
        dataframe["ha_close"] = heikinashi["close"]
        dataframe["ha_high"] = heikinashi["high"]
        dataframe["ha_low"] = heikinashi["low"]

        # Calculate fractals
        dataframe = self.fractals(dataframe)
        dataframe['ha_trend'] = np.where(dataframe['ha_close'] > dataframe['ha_open'], 'bullish', 'bearish')

        # Donchian Channel
        dataframe['dc_upper'] = ta.MAX(dataframe['high'], timeperiod=20)
        dataframe['dc_lower'] = ta.MIN(dataframe['low'], timeperiod=20)
        dataframe['dc_mid'] = (dataframe['dc_upper'] + dataframe['dc_lower']) / 2

        # Chaikin Money Flow (CMF)
        # Calculate Money Flow Multiplier
        mfm = ((dataframe['close'] - dataframe['low']) - (dataframe['high'] - dataframe['close'])) / (dataframe['high'] - dataframe['low'])
        mfm = mfm.replace([np.inf, -np.inf], 0)
        
        # Calculate Money Flow Volume
        mfv = mfm * dataframe['volume']
        
        # Calculate CMF (20-period)
        dataframe['cmf'] = mfv.rolling(window=20).sum() / dataframe['volume'].rolling(window=20).sum()
        
        # Accumulation/Distribution Line (ADL)
        dataframe['adl'] = ta.AD(dataframe)
        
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
        
        # VWAP (Volume Weighted Average Price)
        dataframe['vwap'] = qtpylib.rolling_vwap(dataframe)
        
        # Ichimoku Cloud - Version complète
        dataframe['ichimoku_tenkan'] = (dataframe['high'].rolling(window=9).max() + dataframe['low'].rolling(window=9).min()) / 2
        dataframe['ichimoku_kijun'] = (dataframe['high'].rolling(window=26).max() + dataframe['low'].rolling(window=26).min()) / 2
        dataframe['ichimoku_senkou_a'] = ((dataframe['ichimoku_tenkan'] + dataframe['ichimoku_kijun']) / 2).shift(26)
        dataframe['ichimoku_senkou_b'] = ((dataframe['high'].rolling(window=52).max() + dataframe['low'].rolling(window=52).min()) / 2).shift(26)
        dataframe['ichimoku_chikou'] = dataframe['close'].shift(-26)
        
        # --- Indicateurs de volatilité supplémentaires ---
        # Keltner Channels - Version avec paramètres différents
        for period in [10, 20, 50]:
            dataframe[f'kc_middle_{period}'] = ta.EMA(dataframe, timeperiod=period)
            dataframe[f'kc_upper_{period}'] = dataframe[f'kc_middle_{period}'] + 2 * ta.ATR(dataframe, timeperiod=period)
            dataframe[f'kc_lower_{period}'] = dataframe[f'kc_middle_{period}'] - 2 * ta.ATR(dataframe, timeperiod=period)

        # Keltner Channel standard (10 périodes par défaut)
        dataframe['kc_middle'] = ta.EMA(dataframe, timeperiod=10)
        dataframe['kc_upper'] = dataframe['kc_middle'] + 2 * ta.ATR(dataframe, timeperiod=10)
        dataframe['kc_lower'] = dataframe['kc_middle'] - 2 * ta.ATR(dataframe, timeperiod=10)
        
        # Bollinger Bands - Version avec paramètres différents
        for period in [10, 20, 50]:
            bollinger = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=period, stds=2)
            dataframe[f"bb_lowerband_{period}"] = bollinger["lower"]
            dataframe[f"bb_middleband_{period}"] = bollinger["mid"]
            dataframe[f"bb_upperband_{period}"] = bollinger["upper"]
            dataframe[f"bb_width_{period}"] = (bollinger["upper"] - bollinger["lower"]) / bollinger["mid"]
        
        # --- Indicateurs de momentum supplémentaires ---
        # RSI - Version avec périodes différentes
        for period in [7, 14, 21, 50]:
            dataframe[f'rsi_{period}'] = ta.RSI(dataframe, timeperiod=period)
        
        # Stochastic - Version avec paramètres différents
        for k_period in [5, 14, 21]:
            for d_period in [3, 5, 7]:
                stoch = pta.stoch(high=dataframe['high'], low=dataframe['low'], close=dataframe['close'], 
                         k=k_period, d=d_period)
                
                # Get the actual column names from the stoch DataFrame
                stoch_columns = stoch.columns.tolist()
                
                # Find the k and d columns by looking for the appropriate patterns
                k_col = None
                d_col = None
                
                for col in stoch_columns:
                    if f"STOCHk_{k_period}" in col:
                        k_col = col
                    if f"STOCHd_{d_period}" in col:
                        d_col = col
                
                # Only assign if we found the columns
                if k_col:
                    dataframe[f'stoch_k_{k_period}_{d_period}'] = stoch[k_col]
                if d_col:
                    dataframe[f'stoch_d_{k_period}_{d_period}'] = stoch[d_col]
        
        # --- Indicateurs personnalisés ---
        # Tendance des prix
        dataframe['price_trend'] = np.where(dataframe['close'] > dataframe['ema20'], 'bullish', 'bearish')
        
        # Force de la tendance
        dataframe['trend_strength'] = abs(dataframe['ema20'] - dataframe['ema50']) / dataframe['ema50'] * 100
        
        # Volatilité relative
        dataframe['relative_volatility'] = dataframe['atr'] / dataframe['close'] * 100
        
        # Volume relatif
        dataframe['relative_volume'] = dataframe['volume'] / dataframe['volume'].rolling(window=20).mean()
        
        # Momentum du prix
        dataframe['price_momentum'] = (dataframe['close'] - dataframe['close'].shift(5)) / dataframe['close'].shift(5) * 100
        
        # --- Indicateur Supertrend ---
        dataframe = self.supertrend(dataframe, atr_period=10, multiplier=3.0)
        
        # --- Fin des indicateurs supplémentaires ---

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
        # Condition d'entrée 1 : RSI < 30 (survente) et croisement haussier du MACD 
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

        # Condition d'entrée 5 : Le prix dépasse la bande moyenne de Bollinger avec RSI en zone de force haussière (RSI > 50)
        condition_long_5 = (dataframe["close"] > dataframe["bb_middleband"]) & \
                           (dataframe["rsi"] > 50)
        long_conditions.append(condition_long_5)
        long_conditions_names.append("cond_05_CLOSE_ABOVE_BB_MIDDLE_RSI_BULLISH")

        # Condition d'entrée 6 : Tendance forte (ADX > seuil) + Fisher RSI haussier
        condition_long_6 = (
            (dataframe["adx"] > self.buy_adx_strong.value) &
            (dataframe["fisher_rsi_norma"] > dataframe["fisher_rsi_norma"].shift(1)) &
            (dataframe["fisher_rsi_norma"] < self.buy_fisher_upper.value)
        )
        long_conditions.append(condition_long_6)
        long_conditions_names.append("cond_06_ADX_Strong_Fisher_Up")

        # Condition d'entrée 7 : Volatilité suffisante basée sur ATR
        condition_long_7 = (
            (dataframe['atr'] > dataframe['atr'].rolling(window=20).mean() * 1.2) &
            (dataframe['close'] > dataframe['close'].rolling(window=20).mean())
        )
        long_conditions.append(condition_long_7)
        long_conditions_names.append("cond_07_ATR_VOLATILITY")

        # Condition d'entrée 8 : Croisement haussier EMA13 / EMA26 avec Stochastique sous 20
        condition_long_8 = (
            (dataframe["ema13"] > dataframe["ema26"]) &
            (dataframe["ema13"].shift(1) <= dataframe["ema26"].shift(1)) &
            (dataframe["stoch_k"] < 20)
        )
        long_conditions.append(condition_long_8)
        long_conditions_names.append("cond_08_EMA13_EMA26_Stoch_Under20")

        # Condition d'entrée 9 : TEMA croise au-dessus de la bande inférieure de Bollinger avec RSI > 30
        condition_long_9 = (
            (dataframe["tema"] > dataframe["bb_lowerband"]) &
            (dataframe["tema"].shift(1) <= dataframe["bb_lowerband"].shift(1)) &
            (dataframe["rsi"] > 30)
        )
        long_conditions.append(condition_long_9)
        long_conditions_names.append("cond_09_TEMA_BB_Lower_RSI_Above30")

        # Condition d'entrée 10 : RSI croise au-dessus de 50 avec SAR inférieur au prix de clôture
        condition_long_10 = (
            (dataframe["rsi"] > 50) &
            (dataframe["rsi"].shift(1) <= 50) &
            (dataframe["sar"] < dataframe["close"])
        )
        long_conditions.append(condition_long_10)
        long_conditions_names.append("cond_10_RSI_Above50_SAR_Below_Close")

        # Condition d'entrée 11 : Croisement haussier MACD / Signal avec Stochastique sous 20
        condition_long_11 = (
            (dataframe["macd"] > dataframe["macdsignal"]) &
            (dataframe["macd"].shift(1) <= dataframe["macdsignal"].shift(1)) &
            (dataframe["stoch_k"] < 20)
        )
        long_conditions.append(condition_long_11)
        long_conditions_names.append("cond_11_MACD_Cross_Stoch_Under20")

        # Condition d'entrée 12 : SAR inférieur au prix de clôture avec chandeliers haussiers consécutifs
        condition_long_12 = (
            (dataframe["sar"] < dataframe["close"]) &
            (dataframe["close"] > dataframe["open"]) &
            (dataframe["close"].shift(1) > dataframe["open"].shift(1))
        )
        long_conditions.append(condition_long_12)
        long_conditions_names.append("cond_12_SAR_Below_Close_Bullish_Candles")

        # Condition d'entrée 13 : EMA5 croise au-dessus de l'EMA20 avec volume supérieur à la moyenne
        condition_long_13 = (
            (dataframe["ema5"] > dataframe["ema20"]) &
            (dataframe["ema5"].shift(1) <= dataframe["ema20"].shift(1)) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean())
        )
        long_conditions.append(condition_long_13)
        long_conditions_names.append("cond_13_EMA5_Cross_Volume_Surge")

        # Condition d'entrée 14 : Croisement haussier EMA13 / EMA26 avec volume supérieur à la moyenne
        condition_long_14 = (
            (dataframe["ema13"] > dataframe["ema26"]) &
            (dataframe["ema13"].shift(1) <= dataframe["ema26"].shift(1)) &
            (dataframe["volume"] > dataframe["volume"].rolling(window=20).mean())
        )
        long_conditions.append(condition_long_14)
        long_conditions_names.append("cond_14_EMA13_EMA26_Cross_Volume_Surge")

        # Condition d'entrée 15 : Croisement haussier TEMA / EMA50 avec RSI entre 30 et 50
        condition_long_15 = (
            (dataframe["tema"] > dataframe["ema50"]) &
            (dataframe["tema"].shift(1) <= dataframe["ema50"].shift(1)) &
            (dataframe["rsi"] > 30) &
            (dataframe["rsi"] < 50)
        )
        long_conditions.append(condition_long_15)
        long_conditions_names.append("cond_15_TEMA_EMA50_Cross_RSI_30_50")

        # Condition d'entrée 16 : Tendance forte (ADX > seuil) + Fisher RSI haussier
        condition_long_16 = (
            (dataframe["adx"] > self.buy_adx_strong.value) &
            (dataframe["fisher_rsi_norma"] > dataframe["fisher_rsi_norma"].shift(1)) &
            (dataframe["fisher_rsi_norma"] < self.buy_fisher_upper.value)
        )
        long_conditions.append(condition_long_16)
        long_conditions_names.append("cond_16_ADX_Strong_Fisher_Up")

        # Condition d'entrée 17 : Prix croise au-dessus du VWAP
        condition_long_17 = (
            (dataframe["close"] > dataframe["vwap"]) &
            (dataframe["close"].shift(1) <= dataframe["vwap"].shift(1))
        )
        long_conditions.append(condition_long_17)
        long_conditions_names.append("cond_17_Close_Above_VWAP")

        # --- New conditions for 1-minute timeframe ---
        # Condition d'entrée 18 : CCI en zone de survente et croisement haussier
        condition_long_18 = (
            (dataframe["cci"] < self.buy_cci_lower.value) &
            (dataframe["cci"] > dataframe["cci"].shift(1))
        )
        long_conditions.append(condition_long_18)
        long_conditions_names.append("cond_18_CCI_Oversold_Cross")

        # Condition d'entrée 19 : MFI en zone de survente et croisement haussier
        condition_long_19 = (
            (dataframe["mfi"] < self.buy_mfi_lower.value) &
            (dataframe["mfi"] > dataframe["mfi"].shift(1))
        )
        long_conditions.append(condition_long_19)
        long_conditions_names.append("cond_19_MFI_Oversold_Cross")

        # Condition d'entrée 20 : Williams %R en zone de survente et croisement haussier
        condition_long_20 = (
            (dataframe["willr"] < self.buy_willr_lower.value) &
            (dataframe["willr"] > dataframe["willr"].shift(1))
        )
        long_conditions.append(condition_long_20)
        long_conditions_names.append("cond_20_WilliamsR_Oversold_Cross")

        # Condition d'entrée 21 : OBV croise au-dessus de sa moyenne mobile
        condition_long_21 = (
            (dataframe["obv"] > dataframe["obv"].rolling(window=self.buy_obv_ma_period.value).mean()) &
            (dataframe["obv"].shift(1) <= dataframe["obv"].rolling(window=self.buy_obv_ma_period.value).mean().shift(1))
        )
        long_conditions.append(condition_long_21)
        long_conditions_names.append("cond_21_OBV_Above_MA")

        # Condition d'entrée 22 : CMF passe de négatif à positif
        condition_long_22 = (
            (dataframe["cmf"] > self.buy_cmf_lower.value) &
            (dataframe["cmf"].shift(1) <= self.buy_cmf_lower.value)
        )
        long_conditions.append(condition_long_22)
        long_conditions_names.append("cond_22_CMF_Cross_Positive")

        # Condition d'entrée 23 : Aroon Up croise au-dessus de Aroon Down
        condition_long_23 = (
            (dataframe["aroon_up"] > dataframe["aroon_down"]) &
            (dataframe["aroon_up"].shift(1) <= dataframe["aroon_down"].shift(1)) &
            (dataframe["aroon_up"] > self.buy_aroon_up_min.value)
        )
        long_conditions.append(condition_long_23)
        long_conditions_names.append("cond_23_Aroon_Cross_Up")

        # Condition d'entrée 24 : ROC passe de négatif à positif
        condition_long_24 = (
            (dataframe["roc"] > self.buy_roc_lower.value) &
            (dataframe["roc"].shift(1) <= self.buy_roc_lower.value)
        )
        long_conditions.append(condition_long_24)
        long_conditions_names.append("cond_24_ROC_Cross_Positive")

        # Condition d'entrée 25 : Momentum passe de négatif à positif
        condition_long_25 = (
            (dataframe["mom"] > self.buy_mom_lower.value) &
            (dataframe["mom"].shift(1) <= self.buy_mom_lower.value)
        )
        long_conditions.append(condition_long_25)
        long_conditions_names.append("cond_25_Momentum_Cross_Positive")

        # Condition d'entrée 26 : Ultimate Oscillator en zone de survente et croisement haussier
        condition_long_26 = (
            (dataframe["ultosc"] < self.buy_ultosc_lower.value) &
            (dataframe["ultosc"] > dataframe["ultosc"].shift(1))
        )
        long_conditions.append(condition_long_26)
        long_conditions_names.append("cond_26_UltOsc_Oversold_Cross")

        # Requis pour les longs
        # Requis 1 : Volume supérieur à la moyenne avec un facteur multiplicatif
        required_long_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.5
        long_required.append(required_long_1)
        long_required_names.append("req_01_VOLUME_SURGE")

        # Requis 2 : Tendance haussière des chandeliers Heikin Ashi
        required_long_2 = (dataframe['ha_trend'] == 'bullish')
        long_required.append(required_long_2)
        long_required_names.append("req_02_HA_BULLISH")

        # Requis 3 : ATR au-dessus de sa moyenne sur 20 périodes
        required_long_3 = dataframe['atr'] > dataframe['atr'].rolling(window=20).mean()
        long_required.append(required_long_3)
        long_required_names.append("req_03_ATR_ABOVE_AVG")

        # Requis 4 : Filtre de tendance ADX/DI (Tendance haussière établie)
        required_long_4 = (
            (dataframe['adx'] > self.buy_adx_strong.value) &
            (dataframe['plus_di'] > dataframe['minus_di'])
        )
        long_required.append(required_long_4)
        long_required_names.append("req_04_ADX_DI_UPTREND")
        
        # --- New required conditions for 1-minute timeframe ---
        # Requis 5 : Chaikin Money Flow positif
        required_long_5 = dataframe["cmf"] > 0
        long_required.append(required_long_5)
        long_required_names.append("req_05_CMF_POSITIVE")
        
        # Requis 6 : On Balance Volume en hausse
        required_long_6 = dataframe["obv"] > dataframe["obv"].shift(1)
        long_required.append(required_long_6)
        long_required_names.append("req_06_OBV_RISING")
        
        # Requis 7 : Aroon Up > Aroon Down
        required_long_7 = dataframe["aroon_up"] > dataframe["aroon_down"]
        long_required.append(required_long_7)
        long_required_names.append("req_07_AROON_UP_ABOVE_DOWN")
        
        # Requis 8 : Prix au-dessus de la moyenne mobile à 5 périodes
        required_long_8 = dataframe["close"] > dataframe["sma5"]
        long_required.append(required_long_8)
        long_required_names.append("req_08_PRICE_ABOVE_SMA5")
        
        # Requis 10 : Supertrend en tendance haussière
        required_long_10 = dataframe["supertrend_direction"] == 1
        long_required.append(required_long_10)
        long_required_names.append("req_10_SUPERTREND_BULLISH")

        # Conditions immédiates pour les longs
        # Immédiat 1 : EMA20 croise au-dessus de l'EMA50
        immediate_long_1 = (dataframe["ema20"] > dataframe["ema50"]) & \
                           (dataframe["ema20"].shift(1) <= dataframe["ema50"].shift(1))
        long_immediate.append(immediate_long_1)
        long_immediate_names.append("im_01_EMA20_CROSSES_ABOVE_EMA50")
        
        # --- New immediate conditions for 1-minute timeframe ---
        # Immédiat 2 : CCI croise au-dessus de -100
        immediate_long_2 = (
            (dataframe["cci"] > -100) &
            (dataframe["cci"].shift(1) <= -100)
        )
        long_immediate.append(immediate_long_2)
        long_immediate_names.append("im_02_CCI_CROSSES_ABOVE_MINUS100")
        
        # Immédiat 3 : MFI croise au-dessus de 20
        immediate_long_3 = (
            (dataframe["mfi"] > 20) &
            (dataframe["mfi"].shift(1) <= 20)
        )
        long_immediate.append(immediate_long_3)
        long_immediate_names.append("im_03_MFI_CROSSES_ABOVE_20")
        
        # Immédiat 4 : Williams %R croise au-dessus de -80
        immediate_long_4 = (
            (dataframe["willr"] > -80) &
            (dataframe["willr"].shift(1) <= -80)
        )
        long_immediate.append(immediate_long_4)
        long_immediate_names.append("im_04_WILLR_CROSSES_ABOVE_MINUS80")
        
        # Immédiat 5 : Aroon Up croise au-dessus de 50
        immediate_long_5 = (
            (dataframe["aroon_up"] > 50) &
            (dataframe["aroon_up"].shift(1) <= 50)
        )
        long_immediate.append(immediate_long_5)
        long_immediate_names.append("im_05_AROON_UP_CROSSES_ABOVE_50")
        
        # Immédiat 6 : Supertrend passe de baissier à haussier
        immediate_long_6 = (
            (dataframe["supertrend_direction"] == 1) &
            (dataframe["supertrend_direction"].shift(1) == -1)
        )
        long_immediate.append(immediate_long_6)
        long_immediate_names.append("im_06_SUPERTREND_CROSSES_UP")

        # ===== CONDITIONS SHORT =====
        if self.can_short:
            # Condition d'entrée short 1 : RSI > 70 (surachat) et croisement baissier du MACD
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

            # Condition d'entrée short 4 : Tendance forte (ADX > seuil) + Fisher RSI baissier
            condition_short_4 = (
                (dataframe["adx"] > self.short_adx_strong.value) &
                (dataframe["fisher_rsi_norma"] < dataframe["fisher_rsi_norma"].shift(1)) &
                (dataframe["fisher_rsi_norma"] > self.short_fisher_lower.value)
            )
            short_conditions.append(condition_short_4)
            short_conditions_names.append("short_cond_04_ADX_Strong_Fisher_Down")

            # Requis pour les shorts
            # Requis 1 : Volume supérieur à la moyenne
            required_short_1 = dataframe['volume'] > dataframe['volume'].rolling(window=20).mean() * 1.5
            short_required.append(required_short_1)
            short_required_names.append("short_req_01_VOLUME_SURGE")

            # Requis 2 : Tendance baissière des chandeliers Heikin Ashi
            required_short_2 = (dataframe['ha_trend'] == 'bearish')
            short_required.append(required_short_2)
            short_required_names.append("short_req_02_HA_BEARISH")

            # Requis 3 : ATR au-dessus de sa moyenne
            required_short_3 = dataframe['atr'] > dataframe['atr'].rolling(window=20).mean()
            short_required.append(required_short_3)
            short_required_names.append("short_req_03_ATR_ABOVE_AVG")

            # Requis 4 : Filtre de tendance ADX/DI (Tendance baissière établie)
            required_short_4 = (
                (dataframe['adx'] > self.short_adx_strong.value) &
                (dataframe['minus_di'] > dataframe['plus_di'])
            )
            short_required.append(required_short_4)
            short_required_names.append("short_req_04_ADX_DI_DOWNTREND")

        # Compter le nombre de conditions remplies
        long_required_count = np.sum(long_required, axis=0)
        long_condition_count = np.sum(long_conditions, axis=0)
        long_immediate_count = np.sum(long_immediate, axis=0)

        short_required_count = np.sum(short_required, axis=0)
        short_condition_count = np.sum(short_conditions, axis=0)
        short_immediate_count = np.sum(short_immediate, axis=0)

        # Signaux d'entrée avec condition_minimum séparé
        dataframe['enter_long'] = ((long_condition_count >= self.condition_minimum_long.value) & (long_required_count >= self.buy_required_min.value)) | (long_immediate_count >= 1)
        
        if self.can_short:
            dataframe['enter_short'] = ((short_condition_count >= self.condition_minimum_short.value) & 
                                      (short_required_count >= self.sell_required_min.value)) | (short_immediate_count >= 1)
        else:
            dataframe['enter_short'] = 0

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
        if self.can_short:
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
        long_exit_immediate = []
        long_exit_immediate_names = []

        # Conditions de sortie short
        short_exit_conditions = []
        short_exit_conditions_names = []
        short_exit_immediate = []
        short_exit_immediate_names = []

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
        long_exit_conditions_names.append("exit_EMA_CROSS_DOWN")

        # Sortie longue : CCI en zone de surachat
        condition_exit_long_4 = dataframe["cci"] > self.sell_cci_upper.value
        long_exit_conditions.append(condition_exit_long_4)
        long_exit_conditions_names.append("exit_04_CCI_OVERBOUGHT")

        # Sortie longue : MFI en zone de surachat
        condition_exit_long_5 = dataframe["mfi"] > self.sell_mfi_upper.value
        long_exit_conditions.append(condition_exit_long_5)
        long_exit_conditions_names.append("exit_05_MFI_OVERBOUGHT")

        # Sortie longue : Williams %R en zone de surachat
        condition_exit_long_6 = dataframe["willr"] > self.sell_willr_upper.value
        long_exit_conditions.append(condition_exit_long_6)
        long_exit_conditions_names.append("exit_06_WILLR_OVERBOUGHT")

        # Sortie longue : OBV croise en dessous de sa moyenne mobile
        condition_exit_long_7 = (
            (dataframe["obv"] < dataframe["obv"].rolling(window=self.sell_obv_ma_period.value).mean()) &
            (dataframe["obv"].shift(1) >= dataframe["obv"].rolling(window=self.sell_obv_ma_period.value).mean().shift(1))
        )
        long_exit_conditions.append(condition_exit_long_7)
        long_exit_conditions_names.append("exit_07_OBV_BELOW_MA")

        # Sortie longue : CMF passe de positif à négatif
        condition_exit_long_8 = (
            (dataframe["cmf"] < self.sell_cmf_upper.value) &
            (dataframe["cmf"].shift(1) >= self.sell_cmf_upper.value)
        )
        long_exit_conditions.append(condition_exit_long_8)
        long_exit_conditions_names.append("exit_08_CMF_CROSS_NEGATIVE")

        # Sortie longue : Aroon Down croise au-dessus de Aroon Up
        condition_exit_long_9 = (
            (dataframe["aroon_down"] > dataframe["aroon_up"]) &
            (dataframe["aroon_down"].shift(1) <= dataframe["aroon_up"].shift(1)) &
            (dataframe["aroon_down"] > self.sell_aroon_down_min.value)
        )
        long_exit_conditions.append(condition_exit_long_9)
        long_exit_conditions_names.append("exit_09_AROON_CROSS_DOWN")

        # Sortie longue : ROC passe de positif à négatif
        condition_exit_long_10 = (
            (dataframe["roc"] < self.sell_roc_upper.value) &
            (dataframe["roc"].shift(1) >= self.sell_roc_upper.value)
        )
        long_exit_conditions.append(condition_exit_long_10)
        long_exit_conditions_names.append("exit_10_ROC_CROSS_NEGATIVE")

        # Sortie longue : Momentum passe de positif à négatif
        condition_exit_long_11 = (
            (dataframe["mom"] < self.sell_mom_upper.value) &
            (dataframe["mom"].shift(1) >= self.sell_mom_upper.value)
        )
        long_exit_conditions.append(condition_exit_long_11)
        long_exit_conditions_names.append("exit_11_MOMENTUM_CROSS_NEGATIVE")

        # Sortie longue : Ultimate Oscillator en zone de surachat
        condition_exit_long_12 = dataframe["ultosc"] > self.sell_ultosc_upper.value
        long_exit_conditions.append(condition_exit_long_12)
        long_exit_conditions_names.append("exit_12_ULTOSC_OVERBOUGHT")

        # Sortie longue : Fractals haut avec RSI en zone de surachat
        condition_exit_long_17 = (
            (dataframe["fractals_high"] == True) &
            (dataframe["rsi"] > self.sell_rsi.value)
        )
        long_exit_conditions.append(condition_exit_long_17)
        long_exit_conditions_names.append("exit_17_FRACTALS_HIGH_RSI_OVERBOUGHT")

        # Sortie longue : Supertrend passe de haussier à baissier
        condition_exit_long_18 = (
            (dataframe["supertrend_direction"] == -1) &
            (dataframe["supertrend_direction"].shift(1) == 1)
        )
        long_exit_conditions.append(condition_exit_long_18)
        long_exit_conditions_names.append("exit_18_SUPERTREND_CROSS_DOWN")

        # Sortie longue : Keltner Channel - Prix touche la bande supérieure avec RSI > 70
        condition_exit_long_19 = (
            (dataframe["close"] >= dataframe["kc_upper"]) &
            (dataframe["rsi"] > self.sell_rsi.value)
        )
        long_exit_conditions.append(condition_exit_long_19)
        long_exit_conditions_names.append("exit_19_KELTNER_UPPER_RSI_OVERBOUGHT")

        # Conditions immédiates de sortie longue basées sur Heikin Ashi
        long_exit_immediate_1 = (dataframe['ha_trend'] == 'bearish')
        long_exit_immediate.append(long_exit_immediate_1)
        long_exit_immediate_names.append("exit_HA_Bearish")

        # ===== CONDITIONS DE SORTIE SHORT =====
        if self.can_short:
            # Sortie short : RSI < 30 (survente) ou croisement haussier MACD
            condition_exit_short_1 = (
                (dataframe["rsi"] < self.short_rsi_upper.value) |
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

            # Sortie short : Croisement haussier EMA13 / EMA26
            condition_exit_short_3 = (
                (dataframe["ema13"] > dataframe["ema26"]) &
                (dataframe["ema13"].shift(1) <= dataframe["ema26"].shift(1))
            )
            short_exit_conditions.append(condition_exit_short_3)
            short_exit_conditions_names.append("exit_EMA_CROSS_UP")

            # Sortie short : CCI en zone de survente
            condition_exit_short_4 = dataframe["cci"] < self.short_cci_upper.value
            short_exit_conditions.append(condition_exit_short_4)
            short_exit_conditions_names.append("exit_04_CCI_OVERSOFT")

            # Sortie short : MFI en zone de survente
            condition_exit_short_5 = dataframe["mfi"] < self.short_mfi_upper.value
            short_exit_conditions.append(condition_exit_short_5)
            short_exit_conditions_names.append("exit_05_MFI_OVERSOFT")

            # Sortie short : Williams %R en zone de survente
            condition_exit_short_6 = dataframe["willr"] < self.short_willr_upper.value
            short_exit_conditions.append(condition_exit_short_6)
            short_exit_conditions_names.append("exit_06_WILLR_OVERSOFT")

            # Sortie short : OBV croise en dessous de sa moyenne mobile
            condition_exit_short_7 = (
                (dataframe["obv"] < dataframe["obv"].rolling(window=self.short_obv_ma_period.value).mean()) &
                (dataframe["obv"].shift(1) >= dataframe["obv"].rolling(window=self.short_obv_ma_period.value).mean().shift(1))
            )
            short_exit_conditions.append(condition_exit_short_7)
            short_exit_conditions_names.append("exit_07_OBV_BELOW_MA")

            # Sortie short : CMF passe de positif à négatif
            condition_exit_short_8 = (
                (dataframe["cmf"] < self.short_cmf_upper.value) &
                (dataframe["cmf"].shift(1) >= self.short_cmf_upper.value)
            )
            short_exit_conditions.append(condition_exit_short_8)
            short_exit_conditions_names.append("exit_08_CMF_CROSS_NEGATIVE")

            # Sortie short : Aroon Down croise au-dessus de Aroon Up
            condition_exit_short_9 = (
                (dataframe["aroon_down"] > dataframe["aroon_up"]) &
                (dataframe["aroon_down"].shift(1) <= dataframe["aroon_up"].shift(1)) &
                (dataframe["aroon_down"] > self.short_aroon_down_min.value)
            )
            short_exit_conditions.append(condition_exit_short_9)
            short_exit_conditions_names.append("exit_09_AROON_CROSS_UP")

            # Sortie short : ROC passe de positif à négatif
            condition_exit_short_10 = (
                (dataframe["roc"] < self.short_roc_upper.value) &
                (dataframe["roc"].shift(1) >= self.short_roc_upper.value)
            )
            short_exit_conditions.append(condition_exit_short_10)
            short_exit_conditions_names.append("exit_10_ROC_CROSS_NEGATIVE")

            # Sortie short : Momentum passe de positif à négatif
            condition_exit_short_11 = (
                (dataframe["mom"] < self.short_mom_upper.value) &
                (dataframe["mom"].shift(1) >= self.short_mom_upper.value)
            )
            short_exit_conditions.append(condition_exit_short_11)
            short_exit_conditions_names.append("exit_11_MOMENTUM_CROSS_NEGATIVE")

            # Sortie short : Ultimate Oscillator en zone de survente
            condition_exit_short_12 = dataframe["ultosc"] < self.short_ultosc_upper.value
            short_exit_conditions.append(condition_exit_short_12)
            short_exit_conditions_names.append("exit_12_ULTOSC_OVERSOFT")

            # Sortie short : Fractals bas avec RSI en zone de survente
            condition_exit_short_17 = (
                (dataframe["fractals_low"] == True) &
                (dataframe["rsi"] < self.short_rsi_upper.value)
            )
            short_exit_conditions.append(condition_exit_short_17)
            short_exit_conditions_names.append("exit_17_FRACTALS_LOW_RSI_OVERSOFT")

            # Sortie short : Supertrend passe de haussier à baissier
            condition_exit_short_18 = (
                (dataframe["supertrend_direction"] == -1) &
                (dataframe["supertrend_direction"].shift(1) == 1)
            )
            short_exit_conditions.append(condition_exit_short_18)
            short_exit_conditions_names.append("exit_18_SUPERTREND_CROSS_UP")

            # Sortie short : Keltner Channel - Prix touche la bande inférieure avec RSI < 30
            condition_exit_short_19 = (
                (dataframe["close"] <= dataframe["kc_lower"]) &
                (dataframe["rsi"] < self.short_rsi_upper.value)
            )
            short_exit_conditions.append(condition_exit_short_19)
            short_exit_conditions_names.append("exit_19_KELTNER_LOWER_RSI_OVERSOFT")

            # Conditions immédiates de sortie courte basées sur Heikin Ashi
            short_exit_immediate_1 = (dataframe['ha_trend'] == 'bullish')
            short_exit_immediate.append(short_exit_immediate_1)
            short_exit_immediate_names.append("exit_HA_Bullish")

        # Compter le nombre de conditions remplies
        long_exit_immediate_count = np.sum(long_exit_immediate, axis=0)
        long_exit_conditions_count = np.sum(long_exit_conditions, axis=0)
        
        short_exit_immediate_count = np.sum(short_exit_immediate, axis=0)
        short_exit_conditions_count = np.sum(short_exit_conditions, axis=0)

        # Créer les signaux de sortie avec minimum de conditions
        dataframe['exit_long'] = (long_exit_conditions_count >= self.sell_condition_minimum_long.value) | (long_exit_immediate_count >= 1)
        
        if self.can_short:
            dataframe['exit_short'] = (short_exit_conditions_count >= self.sell_condition_minimum_short.value) | (short_exit_immediate_count >= 1)
        else:
            dataframe['exit_short'] = 0

        # Attribution des tags de sortie
        dataframe['exit_tag'] = ''
        
        # Tags pour les sorties long
        for i, condition in enumerate(long_exit_conditions):
            dataframe.loc[condition & (dataframe['exit_long'] == 1), 'exit_tag'] += f"{long_exit_conditions_names[i]}|"
        
        # Tags pour les sorties short
        if self.can_short:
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
        
        # Utilise pd.concat pour éviter la fragmentation du DataFrame
        supertrend_columns = df[['supertrend', 'supertrend_direction']]
        dataframe = pd.concat([dataframe, supertrend_columns], axis=1)
        
        return dataframe
 