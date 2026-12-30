"""Fit the standalone additive target-encoding estimators on the raw table."""

from target_encoding import TargetEncodingClassifier, TargetEncodingRegressor

from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = True

    def fit(self, X, y):
        # The default spread selection is deterministic and uses no validation split.
        estimator = TargetEncodingRegressor if self.task == "regression" else TargetEncodingClassifier
        self.model_ = estimator(n_jobs=self.n_jobs).fit(X, y)
        if self.task != "regression":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
