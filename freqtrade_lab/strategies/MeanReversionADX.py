"""
MeanReversionADX — stratégie de retour à la moyenne, causale, dérivée des
stratégies propres de la campagne du 23/11/2026 (CombinedBinHAndCluc,
ClucMay72018, BinHV45) avec filtre ADX et sortie trailing.

Indicateurs (tous calculés uniquement sur les bougies passées/présente) :
  - BB(20, 2) sur typical price : bb_lower / bb_mid (entrée Cluc + sortie)
  - BB(40, 2) sur close : lower40, mid40, bbdelta, closedelta, tail (entrée BinHV)
  - EMA(50) : filtre de tendance
  - volume moyen(30) décalé d'une bougie : filtre de volume
  - ADX(14) > 25 : filtre de marché tendance (réduit les faux signaux de range)

Entrée long : (clôture < EMA50 et < 98,5 % de BB basse 20 et volume < 20×
vol moyen précédent) OU (clôture sous BB basse 40 avec bougie à queue courte
et clôture en baisse), le tout avec ADX14 > 25.
Sortie long : clôture > BB médiane 20, ROI 1,8 %, stop -5 %, ou trailing
0,5 % déclenché après +1,2 %.

Validation : 5 variantes × 8 périodes × 4 timeframes (5m/15m/1h/4h),
dont 5 périodes hors échantillon. Voir STRATEGIE-MeanReversionADX.md.
"""

from pandas import DataFrame
import talib.abstract as ta
import freqtrade.vendor.qtpylib.indicators as qtpylib

from freqtrade.strategy import IStrategy


class MeanReversionADX(IStrategy):
    """Retour à la moyenne sur Bandes de Bollinger, filtré par l'ADX."""

    INTERFACE_VERSION = 3
    timeframe = '5m'

    minimal_roi = {"0": 0.018}
    stoploss = -0.05

    trailing_stop = True
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.012
    trailing_only_offset_is_reached = True

    can_short = False
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # EMA200 + marges : assez de historique pour que tous les indicateurs soient prêts.
    startup_candle_count = 260
    process_only_new_candles = False

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Bollinger 20 sur le prix typique : entrée "Cluc", sortie médiane.
        bb20 = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe['bb_lower'] = bb20['lower']
        dataframe['bb_mid'] = bb20['mid']
        dataframe['bb_upper'] = bb20['upper']

        # Bollinger 40 sur la clôture : entrée "BinHV" (queue courte, bougie en baisse).
        bb40 = qtpylib.bollinger_bands(dataframe['close'], window=40, stds=2)
        dataframe['lower40'] = bb40['lower']
        dataframe['mid40'] = bb40['mid']
        dataframe['bbdelta'] = (bb40['mid'] - bb40['lower']).abs()
        dataframe['closedelta'] = (dataframe['close'] - dataframe['close'].shift(1)).abs()
        dataframe['tail'] = (dataframe['close'] - dataframe['low']).abs()

        dataframe['ema50'] = ta.EMA(dataframe, timeperiod=50)
        dataframe['ema200'] = ta.EMA(dataframe, timeperiod=200)
        # .shift(1) garantit qu'aucune donnée de la bougie en cours ne fuit dans le filtre.
        dataframe['volmean30'] = dataframe['volume'].rolling(30).mean()
        dataframe['adx14'] = ta.ADX(dataframe)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cluc = (
            (dataframe['close'] < dataframe['ema50'])
            & (dataframe['close'] < 0.985 * dataframe['bb_lower'])
            & (dataframe['volume'] < dataframe['volmean30'].shift(1) * 20)
            & (dataframe['volume'] > 0)
            & (dataframe['adx14'] > 25)
        )
        binhv = (
            (dataframe['lower40'].shift(1) > 0)
            & (dataframe['bbdelta'] > dataframe['close'] * 0.008)
            & (dataframe['closedelta'] > dataframe['close'] * 0.0175)
            & (dataframe['tail'] < dataframe['bbdelta'] * 0.25)
            & (dataframe['close'] < dataframe['lower40'].shift(1))
            & (dataframe['close'] <= dataframe['close'].shift(1))
            & (dataframe['adx14'] > 25)
        )
        dataframe.loc[cluc | binhv, 'enter_long'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe['close'] > dataframe['bb_mid'], 'exit_long'] = 1
        return dataframe
