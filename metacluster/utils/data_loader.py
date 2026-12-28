#!/usr/bin/env python
# Created by "Thieu" at 23:33, 21/05/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.utils.validation import check_consistent_length


class Data:
    """
    The structure of our supported Data class

    Parameters
    ----------
    X : np.ndarray
        The features of your data

    y : np.ndarray, Optional, default=None
        The labels of your data, for clustering problem, this can be None
    """

    SUPPORT = {"scaler": ["StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler", "Normalizer"]}

    def __init__(self, X, y=None, name="Unknown"):
        check_consistent_length(X, y)
        self.X = np.asarray(X)
        self.y = None if y is None else np.asarray(y)
        self.name = name
        self.X_train, self.y_train, self.X_test, self.y_test = None, None, None, None

        self.X_val, self.y_val = None, None

    def split_train_test(
        self, test_size=0.2, train_size=None, random_state=41, shuffle=True, stratify=None, inplace=True
    ):
        """Split aligned rows. With inplace=False, return X_train, X_test, y_train, y_test."""
        train, test = train_test_split(
            np.arange(len(self.X)),
            test_size=test_size,
            train_size=train_size,
            random_state=random_state,
            shuffle=shuffle,
            stratify=stratify,
        )
        result = self.X[train], self.X[test], self._labels(train), self._labels(test)
        if not inplace:
            return result
        self.X_train, self.X_test, self.y_train, self.y_test = result
        self.X_val, self.y_val = None, None

    def _labels(self, rows):
        return None if self.y is None else np.asarray(self.y)[rows]

    def split_train_val_test(
        self, val_size=0.2, test_size=0.2, random_state=41, shuffle=True, stratify=None, inplace=True
    ):
        """Reserve test first. Both fractions refer to the full dataset.

        Pass a label array for stratification. With inplace=False, return training,
        validation and test features followed by their three label arrays.
        """
        if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
            raise ValueError("val_size and test_size must be positive fractions summing to less than 1.")
        rows = np.arange(len(self.X))
        pool, test = train_test_split(
            rows, test_size=test_size, random_state=random_state, shuffle=shuffle, stratify=stratify
        )
        strat = None if stratify is None else np.asarray(stratify)[pool]
        train, val = train_test_split(
            pool,
            test_size=int(np.ceil(val_size * len(rows))),
            random_state=random_state,
            shuffle=shuffle,
            stratify=strat,
        )
        parts = (
            self.X[train],
            self.X[val],
            self.X[test],
            self._labels(train),
            self._labels(val),
            self._labels(test),
        )
        if not inplace:
            return parts
        self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test = parts

    def scale_splits(self, method="MinMaxScaler", **kwargs):
        """Fit one scaler on training rows and transform all available splits in place."""
        if self.X_train is None:
            raise ValueError("Split the data before calling scale_splits.")
        train, scaler = self.scale(self.X_train, method=method, **kwargs)
        val = None if self.X_val is None else scaler.transform(self.X_val)
        test = None if self.X_test is None else scaler.transform(self.X_test)
        self.X_train, self.X_val, self.X_test = train, val, test
        return scaler

    def training_data(self):
        """Return a training-only Data object when a split exists."""
        if self.X_train is None:
            return self
        return Data(self.X_train, self.y_train, name=self.name)

    @staticmethod
    def scale(X, method="MinMaxScaler", **kwargs):
        if method in Data.SUPPORT["scaler"]:
            scaler = getattr(preprocessing, method)(**kwargs)
            data = scaler.fit_transform(X)
            return data, scaler
        raise ValueError(f"Data class doesn't support scaling method name: {method}")

    def set_train_test(self, X_train=None, y_train=None, X_test=None, y_test=None):
        """
        Function use to set your own X_train, y_train, X_test, y_test in case you don't want to use our split function

        Parameters
        ----------
        X_train : np.ndarray
        y_train : np.ndarray
        X_test : np.ndarray
        y_test : np.ndarray
        """
        check_consistent_length(X_train, y_train)
        check_consistent_length(X_test, y_test)
        self.X_val, self.y_val = None, None
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

    def get_name(self):
        return self.name


def get_dataset(dataset_name):
    """
    Helper function to retrieve the data

    Parameters
    ----------
    dataset_name : str
        Name of the dataset

    Returns
    -------
    data: Data
        The instance of Data class, that hold X and y variables.
    """
    dir_root = f"{Path(__file__).parent.parent.__str__()}/data"
    list_path = Path(f"{dir_root}").glob("*.csv")
    list_datasets = sorted(pf.stem for pf in list_path)

    if dataset_name not in list_datasets:
        print(f"MetaCluster currently does not have '{dataset_name}' data in its database....")
        print("+ List of the supported datasets are:")
        for idx, dataset in enumerate(list_datasets):
            print(f"\t{idx + 1}: {dataset}")
    else:
        df = pd.read_csv(f"{dir_root}/{dataset_name}.csv", header=None)
        data = Data(np.array(df.iloc[:, 0:-1]), np.array(df.iloc[:, -1]), name=dataset_name)
        print(f"Requested dataset: {dataset_name} found and loaded!")
        return data
