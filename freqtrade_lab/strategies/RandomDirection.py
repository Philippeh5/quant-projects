"""Second control: random entries, as rare as a model's, with exactly the same exits."""
import hashlib
import os

import numpy as np
from pandas import DataFrame

from NaiveDirection import NaiveDirection


class RandomDirection(NaiveDirection):
    rate = float(os.environ.get("RANDOM_RATE", "0.05"))  # chance of a signal on each candle
    seed = os.environ.get("RANDOM_SEED", "0")

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        key = hashlib.sha256(f"{self.seed}|{metadata['pair']}".encode()).digest()
        draw = np.random.default_rng(int.from_bytes(key[:8], "big")).random(len(dataframe))
        column = "enter_long" if self.direction == "long" else "enter_short"
        dataframe.loc[(draw < self.rate) & (dataframe["volume"] > 0), column] = 1
        return dataframe
