"""TabSil 1.5 with its default inference settings (tabsil 0.2.2), the weights loaded from weights_dir.

The default inference is an ensemble of 8 members; its settings ship in the checkpoint's config.json.
"""

from pathlib import Path

import numpy as np
from tabsil import TabSilClassifier, TabSilRegressor

from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = False

    def fit(self, X, y):
        kind = TabSilRegressor if self.task == "regression" else TabSilClassifier
        # A local folder holding model.safetensors and config.json: nothing is downloaded.
        # tabsil has no n_jobs option: the runner already caps threads to self.n_jobs.
        self.model_ = kind(Path(self.weights_dir), device=self.device, random_state=self.seed)
        self.model_.fit(np.asarray(X, dtype=np.float64), y)
        if self.task != "regression":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float64))

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float64))
