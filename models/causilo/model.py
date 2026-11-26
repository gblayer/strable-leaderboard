"""Causilo 1.0 with its pinned STRABLE checkpoints."""

from pathlib import Path

from causilo import CausiloClassifier, CausiloRegressor

from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = False

    def fit(self, X, y):
        regression = self.task == "regression"
        cls = CausiloRegressor if regression else CausiloClassifier
        weights = Path(self.weights_dir) / ("regressor" if regression else "classifier")
        self.model_ = cls(
            model_version="1.0",
            checkpoint_path=weights,
            random_state=self.seed,
            device=self.device,
        ).fit(X, y)
        if not regression:
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
