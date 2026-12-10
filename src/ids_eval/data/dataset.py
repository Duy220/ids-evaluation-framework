from dataclasses import dataclass

import pandas as pd


@dataclass
class Dataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    def as_tuple(self):
        return self.X_train, self.X_test, self.y_train, self.y_test
