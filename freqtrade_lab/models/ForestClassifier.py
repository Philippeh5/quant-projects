"""Random forest for FreqAI (the bundled SKLearnRandomForestClassifier fails on string labels in 2026.10)."""
from sklearn.ensemble import RandomForestClassifier

from freqtrade.freqai.base_models.BaseClassifierModel import BaseClassifierModel


class ForestClassifier(BaseClassifierModel):
    def fit(self, data_dictionary, dk, **kwargs):
        x = data_dictionary["train_features"].to_numpy()
        y = data_dictionary["train_labels"].to_numpy()[:, 0]
        model = RandomForestClassifier(**self.model_training_parameters)
        model.fit(x, y, sample_weight=data_dictionary["train_weights"])
        return model
