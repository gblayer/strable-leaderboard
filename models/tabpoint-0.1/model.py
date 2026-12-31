"""TabPOINT (RGK Lab, University of Toronto) at its package's fixed protocol, the weights loaded from weights_dir.

One pretrained network for classification and regression, used in context: the training rows of the fold are its
context and nothing is trained per table. The protocol has no hyperparameters and is deterministic (8 fixed views of
the table are averaged), so the model takes no seed, and it selects nothing on held-out training rows. The two
execution options switched on below are the ones the package documents for a GPU, torch.compile and
FlashAttention-4; they change predictions by half-precision rounding only.
"""

import tabpoint
from tabpoint import TabPOINTClassifier, TabPOINTRegressor

from strable_leaderboard.model import StrableModel


def switch_on_speed_options() -> None:
    """torch.compile and FlashAttention-4 for a GPU run. FlashAttention-4 (flash-attn-4) is required: the library
    reports "on", "not installed" (the package does not import) or "failed" (a call failed on this GPU)."""
    tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
    state = tabpoint.speed_status()["flash_attention"]
    if state != "on":
        raise RuntimeError(
            f"TabPOINT: FlashAttention-4 is {state} in this environment, and the model's speed on long tables relies "
            "on it. Install flash-attn-4 (the `fast` extra of tabpoint; a line of env/requirements.in).")


class Model(StrableModel):
    end_to_end = False

    def fit(self, X, y):
        if str(self.device).startswith("cuda"):
            switch_on_speed_options()
        kind = TabPOINTRegressor if self.task == "regression" else TabPOINTClassifier
        self.model_ = kind(checkpoint=str(self.weights_dir), device=self.device)
        self.model_.fit(X, y)
        if self.task != "regression":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
