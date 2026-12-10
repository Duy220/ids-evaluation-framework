import logging
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from ids_eval.data.dataset import Dataset
from ids_eval.dto.run_config import RunConfig
from ids_eval.enumeration.internal_label import InternalLabel
from ids_eval.enumeration.preprocess_method import PreprocessMethod


class DatasetPreprocessor:
    """Handles all preprocessing of datasets, including scaling, encoding, and imputation."""

    def __init__(self, config: RunConfig):
        self.config: RunConfig = config
        self.metadata = {"steps": []}
        self.scalers = {}
        self.encoders = {}
        self.logger = logging.getLogger(__name__)

    def preprocess(self, datasets: list[pd.DataFrame]) -> list[pd.DataFrame]:

        preprocessed_datasets = []

        for i, dataset in enumerate(datasets):
            self.logger.info(f"Preprocessing dataset {i}...")

            X_train, X_test, y_train, y_test = dataset
            data = Dataset(X_train.copy(), X_test.copy(), y_train.copy(), y_test.copy())

            preprocess_configs = self.config.data_manager.dataset[i].preprocess or []
            #if not preprocess_configs:
            #    preprocessed_datasets.append(processed_df)
            #    continue
            ordered_configs = (
                [c for c in preprocess_configs
                 if c.method not in (PreprocessMethod.REMOVE_CLASS, PreprocessMethod.REMOVE_DUPLICATE_ROWS)]
                + [c for c in preprocess_configs if c.method == PreprocessMethod.REMOVE_DUPLICATE_ROWS]
            )

            for config in ordered_configs:
                method = config.method

                self.logger.debug(f"Applying preprocessing method: {method.value}")

                # Determine columns to apply the transformation on
                if config.auto_columns:
                    if method in [
                        PreprocessMethod.MIN_MAX,
                        PreprocessMethod.STANDARD,
                        PreprocessMethod.IMPUTE_MEAN,
                        PreprocessMethod.IMPUTE_MEDIAN,
                    ]:
                        cols = data.X_train.select_dtypes(include=["number"]).columns.tolist()
                    elif method in [PreprocessMethod.LABEL, PreprocessMethod.ONE_HOT]:
                        cols = data.X_train.select_dtypes(include=["object", "category", "string"]).columns.tolist()
                    elif method == PreprocessMethod.IMPUTE_MOST_FREQUENT:
                        cols = data.X_train.columns.tolist()
                    else:
                        cols = config.columns or []  # Fallback to specified columns
                else:
                    cols = config.columns or []

                # never preprocess "target_label" or "attack_category" remove from cols
                cols = [col for col in cols if col not in InternalLabel.__values__()]

                match method:
                    case PreprocessMethod.REMOVE_DUPLICATE_ROWS:
                        data = self._remove_duplicate_rows(data)
                    case PreprocessMethod.REMOVE_NAN_ROWS:
                        data.X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
                        data.X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

                        train_mask = data.X_train.notna().all(axis=1)
                        test_mask = data.X_test.notna().all(axis=1)

                        data.X_train = data.X_train.loc[train_mask]
                        data.y_train = data.y_train.loc[train_mask]

                        data.X_test = data.X_test.loc[test_mask]
                        data.y_test = data.y_test.loc[test_mask]

                    case PreprocessMethod.REMOVE_SINGLE_VALUE_COLUMNS:
                        data = self._remove_single_value_columns(data, cols)
                    case PreprocessMethod.REMOVE_CLASS:
                        data = self._remove_class(data, cols)
                    case PreprocessMethod.REMOVE_COLUMNS:
                        data = self._remove_columns(data, cols)
                    case PreprocessMethod.MIN_MAX:
                        data = self._scale_min_max(data, cols)
                    case PreprocessMethod.STANDARD:
                        data = self._scale_standard(data, cols)
                    case PreprocessMethod.LABEL:
                        data = self._encode_label(data, cols)
                    case PreprocessMethod.ONE_HOT:
                        data = self._encode_one_hot(data, cols)
                    case PreprocessMethod.IMPUTE_MEAN:
                        data = self._impute(data, cols, strategy="mean")
                    case PreprocessMethod.IMPUTE_MEDIAN:
                        data = self._impute(data, cols, strategy="median")
                    case PreprocessMethod.IMPUTE_MOST_FREQUENT:
                        data = self._impute(data, cols, strategy="most_frequent")
                    case PreprocessMethod.CAST_NUMERIC:
                        data = self._cast_numeric(data, cols)
                    case PreprocessMethod.NONE:
                        self.logger.info("Preprocessing method 'none' specified; no action taken.")
                    case _:
                        self.logger.error(f"Unsupported normalization method: {method}")
                        raise ValueError(f"Unsupported normalization method {method}")

            preprocessed_datasets.append((data.X_train, data.X_test, data.y_train, data.y_test))

        self.logger.info("All datasets have been preprocessed.")

        return preprocessed_datasets

    def _remove_class(self, df: Dataset, classes: list[str]) -> pd.DataFrame:

        if not classes:
            self.logger.warning("Class removal skipped: no classes specified.")
            return df

        # Remove rows where attack_category is in the list of classes to remove
        train_mask = ~df.y_train.isin(classes)
        test_mask = ~df.y_test.isin(classes)

        df.X_train = df.X_train.loc[train_mask]
        df.y_train = df.y_train.loc[train_mask]

        df.X_test = df.X_test.loc[test_mask]
        df.y_test = df.y_test.loc[test_mask]

        removed_train = int((~train_mask).sum())
        removed_test = int((~test_mask).sum())
        removed_count = removed_train + removed_test

        if removed_count > 0:
            self.logger.info(f"Removed {removed_count} rows with classes: {classes}")
        else:
            self.logger.info(f"No rows found with classes: {classes}")

        self.metadata["steps"].append({
            "action": "remove_class",
            "classes": classes,
            "removed_rows": removed_count,
            "removed_train": removed_train,
            "removed_test": removed_test
        })

        return df

    def _remove_duplicate_rows(self, df: Dataset) -> pd.DataFrame:

        n_train = len(df.X_train)

        key = pd.concat([df.X_train, df.X_test], axis=0, ignore_index=True)
        key["__y"] = np.concatenate([df.y_train.to_numpy(), df.y_test.to_numpy()])
    
        keep = ~key.duplicated(keep="first").to_numpy()
        keep_train, keep_test = keep[:n_train], keep[n_train:]

        df.X_train, df.y_train = df.X_train.iloc[keep_train], df.y_train.iloc[keep_train]
        df.X_test, df.y_test = df.X_test.iloc[keep_test], df.y_test.iloc[keep_test]

        dedup_train = int((~keep_train).sum())
        dedup_test = int((~keep_test).sum())

        dedup_count = dedup_train + dedup_test
        if dedup_count:
            self.logger.info(f"Removed {dedup_count} duplicated rows.")

        self.metadata["steps"].append({
            "action": "remove_duplicate_rows",
            "count": dedup_count,
            "dedup_train": dedup_train,
            "dedup_test": dedup_test
        })

        return df

    def _remove_single_value_columns(self, df: Dataset, cols) -> pd.DataFrame:

        single_val_cols = [col for col in cols if df.X_train[col].nunique() <= 1]
        if single_val_cols:
            df.X_train.drop(columns=single_val_cols, inplace=True)
            df.X_test.drop(columns=single_val_cols, inplace=True)

            assert df.X_train.columns.equals(df.X_test.columns)

            self.logger.info(f"Removing {len(single_val_cols)} single-value columns: {single_val_cols}.")

        self.metadata["steps"].append({"action": "remove_single_value_columns", "columns": single_val_cols})
        return df

    def _remove_columns(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Column removal skipped: no columns specified.")
            return df

        df.X_train = df.X_train.drop(columns=columns)
        df.X_test = df.X_test.drop(columns=columns)

        self.logger.info(f"Removed {len(columns)} columns.")
        self.metadata["steps"].append({"action": "remove_columns", "columns": columns})

        return df

    def _scale_min_max(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Min-Max scaling skipped: no columns specified.")
            return df

        scaler = MinMaxScaler()
        df.X_train[columns] = scaler.fit_transform(df.X_train[columns])
        df.X_test[columns] = scaler.transform(df.X_test[columns])

        self.logger.info(f"Normalized {len(columns)} columns using Min-Max Scaling.")
        self.scalers["min_max"] = scaler
        self.metadata["steps"].append({"action": "min_max_scaling", "columns": columns})

        return df

    def _encode_label(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Label encoding skipped: no columns specified.")
            return df

        for col in columns:
            le = LabelEncoder()
            df.X_train[col] = df.X_train[col].astype("string").fillna("MISSING")
            df.X_test[col] = df.X_test[col].astype("string").fillna("MISSING")
            self.encoders[col] = le

            le.fit(df.X_train[col])
            unknown_values = set(df.X_test[col].unique()) - set(le.classes_)

            if unknown_values:
                self.logger.warning(f"Column '{col}' contains {len(unknown_values)} unseen categories.")

            df.X_train[col] = le.transform(df.X_train[col])

            mapping = dict(zip(le.classes_, range(len(le.classes_))))

            df.X_test[col] = df.X_test[col].map(mapping).fillna(-1).astype(int)


        self.logger.info(f"Encoded {len(columns)} columns using label encoding.")
        self.metadata["steps"].append({"action": "encode", "columns": columns, "type": "label_encoding"})

        return df

    def _encode_one_hot(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("One-hot encoding skipped: no columns specified.")
            return df

        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

        one_hot_train = encoder.fit_transform(df.X_train[columns])
        one_hot_test = encoder.transform(df.X_test[columns])

        self.encoders["one_hot"] = encoder

        feature_names = encoder.get_feature_names_out(columns)
        one_hot_train_df = pd.DataFrame(one_hot_train, columns=feature_names, index=df.X_train.index)
        one_hot_test_df = pd.DataFrame(one_hot_test, columns=feature_names, index=df.X_test.index)

        df.X_train = pd.concat([df.X_train.drop(columns=columns), one_hot_train_df], axis=1)
        df.X_test = pd.concat([df.X_test.drop(columns=columns), one_hot_test_df], axis=1)

        self.logger.info(f"One-hot encoded {len(columns)} columns.")
        self.metadata["steps"].append({"action": "encode", "columns": columns, "type": "one_hot_encoding"})

        return df

    def _scale_standard(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Standard scaling skipped: no columns specified.")
            return df

        scaler = StandardScaler()
        scaler.fit(df.X_train[columns])

        df.X_train[columns] = scaler.transform(df.X_train[columns])
        df.X_test[columns] = scaler.transform(df.X_test[columns])

        self.logger.info(f"Standard scaled {len(columns)} columns.")
        self.scalers["standard"] = scaler
        self.metadata["steps"].append({"action": "standard_scaling", "columns": columns})

        return df

    def _impute(
        self, df: Dataset, columns: list[str], strategy: Literal["mean", "median", "most_frequent"]
    ) -> pd.DataFrame:

        if not columns:
            self.logger.warning(f"Imputation with strategy '{strategy}' skipped: no columns specified.")
            return df

        imputer = SimpleImputer(strategy=strategy, keep_empty_features=True)
        imputer.fit(df.X_train[columns])

        df.X_train[columns] = imputer.transform(df.X_train[columns])
        df.X_test[columns] = imputer.transform(df.X_test[columns])

        self.logger.info(f"Imputed {len(columns)} columns using strategy '{strategy}'.")
        self.metadata["steps"].append({"action": "impute", "columns": columns, "strategy": strategy})
        return df

    def _cast_numeric(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Cast to numeric skipped: no columns specified.")
            return df

        for col in columns:
            if col in df.X_train.columns:
                df.X_train[col] = pd.to_numeric(df.X_train[col], errors="coerce")
                df.X_test[col] = pd.to_numeric(df.X_test[col], errors="coerce")
            else:
                self.logger.warning(f"Column '{col}' not found for casting to numeric.")

        self.logger.info(f"Cast {len(columns)} columns to numeric (coerce errors).")
        self.metadata["steps"].append({"action": "cast_numeric", "columns": columns})

        return df
