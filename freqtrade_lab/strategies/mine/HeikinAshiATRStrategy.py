from freqtrade.strategy.interface import IStrategy
from pandas import DataFrame
import talib.abstract as ta

class HeikinAshiATRStrategy(IStrategy):
    # Stratégie basée sur le timeframe de 1 minute (peut être ajusté à 5m ou 15m selon le style de trading)
    timeframe = '1m'
    stoploss = -0.15  # Stop-loss par défaut de 15%
    minimal_roi = {
        "0": 0.5,    # ROI de 10% dès l'ouverture
        "10": 0.03,   # ROI de 5% après 10 minutes
        "30": 0.02,   # ROI de 3% après 30 minutes
        "60": 0.01,   # ROI de 1% après 60 minutes
        "120": 0.005
    }
    # Paramètres de la stratégie (personnalisables)
    atr_period = 14
    ema_period = 200
    rsi_period = 14
    rsi_buy_threshold = 40  # RSI inférieur à 40 pour un signal d'achat (moins strict que 30)
    rsi_sell_threshold = 60  # RSI supérieur à 60 pour un signal de vente (moins strict que 70)
    stoch_slowk_period = 14
    stoch_slowd_period = 3

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Heikin Ashi Candle (calcul manuel)
        dataframe['heikin_open'] = 0.0
        dataframe['heikin_close'] = (dataframe['open'] + dataframe['high'] + dataframe['low'] + dataframe['close']) / 4
        dataframe['heikin_open'] = (dataframe['open'].shift(1) + dataframe['close'].shift(1)) / 2
        dataframe['heikin_high'] = dataframe[['heikin_open', 'heikin_close', 'high']].max(axis=1)
        dataframe['heikin_low'] = dataframe[['heikin_open', 'heikin_close', 'low']].min(axis=1)

        # Average True Range (ATR)
        dataframe['atr'] = ta.ATR(dataframe['high'], dataframe['low'], dataframe['close'], timeperiod=self.atr_period)

        # Moyenne Mobile Exponentielle (EMA)
        dataframe['ema'] = ta.EMA(dataframe['close'], timeperiod=self.ema_period)

        # Relative Strength Index (RSI)
        dataframe['rsi'] = ta.RSI(dataframe['close'], timeperiod=self.rsi_period)

        # Stochastic Oscillator
        stoch = ta.STOCH(dataframe['high'], dataframe['low'], dataframe['close'], fastk_period=14, slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0)
        dataframe['stoch_k'] = stoch[0]
        dataframe['stoch_d'] = stoch[1]

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                (dataframe['heikin_close'] > dataframe['heikin_open']) &  # Heikin Ashi indiquant une tendance haussière
                (dataframe['rsi'] < self.rsi_buy_threshold) &  # RSI inférieur au seuil d'achat
                (dataframe['close'] > dataframe['ema']) &  # Le prix est au-dessus de l'EMA 200 (tendance haussière)
                (dataframe['stoch_k'] < 30) &  # Stochastique sous 30 (sur-vente)
                (dataframe['stoch_k'] > dataframe['stoch_d'])  # Croisement haussier de Stochastique
            ),
            'buy'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                (dataframe['heikin_close'] < dataframe['heikin_open']) &  # Heikin Ashi indiquant une tendance baissière
                (dataframe['rsi'] > self.rsi_sell_threshold) &  # RSI supérieur au seuil de vente
                (dataframe['close'] < dataframe['ema']) &  # Le prix est en-dessous de l'EMA 200 (tendance baissière)
                (dataframe['stoch_k'] > 70) &  # Stochastique au-dessus de 70 (sur-achat)
                (dataframe['stoch_k'] < dataframe['stoch_d'])  # Croisement baissier de Stochastique
            ),
            'sell'] = 1
        return dataframe
