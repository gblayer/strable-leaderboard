"""TabPFN-4-Plus (Prior Labs): TabPFN-4 end to end on Prior Labs' hosted API, with the API's own text processing:
"TabPFN-4 Plus, the default in our API" (https://priorlabs.ai/technical-reports/tabpfn-4-preview).

Prior Labs' client, tabpfn-client, as its documentation says: ``create_default_for_version("v4")``, every setting at
its default (no Thinking), the raw table sent as it is, its string columns in the pandas ``string`` dtype "so they can
be detected as text" (https://docs.priorlabs.ai/capabilities/text-features). ``fit`` uploads the training rows,
``predict`` the test rows without their labels; the regressor returns the mean. The reply gives the version of the
service and its own seconds, which the runner records with each row.
"""

import os

import numpy as np

from strable_leaderboard.api import KEY, URL
from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = True  # the API reads strings, numbers, dates and missing values

    def _prepare(self, X):
        return X.astype({c: "string" for c in X.columns if X[c].dtype == object})

    def fit(self, X, y):
        # Read when the client is imported; every table is uploaded, never matched with one sent before
        os.environ.update(TABPFN_CLIENT_API_URL=os.environ[URL], TABPFN_CLIENT_DEDUP_DATASETS="false")
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor, set_access_token

        set_access_token(os.environ[KEY])
        cls = TabPFNRegressor if self.task == "regression" else TabPFNClassifier
        self.model_ = cls.create_default_for_version("v4", random_state=self.seed)
        self.model_.fit(self._prepare(X), y)
        if self.task != "regression":
            self.classes_ = self.model_.classes_
        return self

    def _report(self):
        """The service's version and its seconds: the fit and the prediction, without the waits in its queue."""
        self.api_version = self.model_._last_meta.get("package_version")
        times = self.model_.get_timings()
        stages = [(times[call] or {}).get(stage) for call, stage in [
            ("fit", "train_set_transform_s"), ("fit", "fit_s"), ("predict", "test_set_transform_s"), ("predict", "predict_s")]]
        if None not in stages:  # else the board keeps its own wall-clock time
            self.api_seconds = sum(stages)

    def predict(self, X):
        if self.task != "regression":
            return self.classes_[self.predict_proba(X).argmax(axis=1)]
        pred = np.asarray(self.model_.predict(self._prepare(X)), dtype=float)
        self._report()
        return pred

    def predict_proba(self, X):
        proba = np.asarray(self.model_.predict_proba(self._prepare(X)), dtype=float)
        self._report()
        return proba
