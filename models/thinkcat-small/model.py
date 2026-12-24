"""Thinkcat-Small with its default inference settings (thinkcat 1.0.2), weights loaded from weights_dir."""

from pathlib import Path

import numpy as np

from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = False

    def fit(self, X, y):
        from thinkcat import ThinkcatClassifier, ThinkcatRegressor

        kind = ThinkcatRegressor if self.task == "regression" else ThinkcatClassifier
        # Load pinned weights strictly from weights_dir (no network access during evaluation).
        self.model_ = kind(
            size="small",
            mode="default",
            checkpoint_path=Path(self.weights_dir),
            device=self.device,
            random_state=self.seed,
        )
        self.model_.fit(X, np.asarray(y))
        if self.task != "regression":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
