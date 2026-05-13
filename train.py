from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from preprocess import load_raw_dataset, split_data, calculate_f1_score


# Abstract based class that you should
# use to implement the model
class Model(ABC):
    def __init__(self) -> None:
        """Initialize the model"""
        raise NotImplementedError()

    @abstractmethod
    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        """Make prediction given the input features

        Args:
            x (np.ndarray): input features of shape (rows, cols)
        """
        raise NotImplementedError()

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Make prediction given the input features

        Args:
            x (np.ndarray): input features of shape (rows, cols)

        Returns:
            np.array: The prediction
        """
        raise NotImplementedError()


# <-------- Start implementing your model here -------->
class CustomModel(Model):
    def __init__(self) -> None:
        """Initialize the model"""
        self._model = HistGradientBoostingClassifier(
            max_iter=500,
            max_depth=None,
            max_leaf_nodes=127,
            learning_rate=0.05,
        )
        self._threshold = 0.5

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        """Make prediction given the input features

        Args:
            x (np.ndarray): input features of shape (rows, cols)
        """
        self._model.fit(x_train, y_train)
        proba = self._model.predict_proba(x_train)[:, 1]
        best_thresh, best_f1 = 0.5, 0.0
        for t in np.linspace(0.1, 0.9, 81):
            f1 = f1_score(y_train, (proba >= t).astype(int))
            if f1 > best_f1:
                best_f1, best_thresh = f1, t
        self._threshold = best_thresh

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Make prediction given the input features

        Args:
            x (np.ndarray): input features of shape (rows, cols)

        Returns:
            np.array: The prediction
        """
        proba = self._model.predict_proba(x)[:, 1]
        return (proba >= self._threshold).astype(int)


# <-------- Start end implementing your model here -------->


# <-------- Start implementing your data preprocessing here -------->
def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the dataframe

    Args:
        df (pd.DataFrame): Dataframe need to preprocess

    Returns:
        pd.DataFrame: processed dataframe
    """
    # We don't do anything here
    return df.copy()


def preprocess_data(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
):
    """Preprocess dataset. Make sure that we don't have data leakage

    Args:
        df (pd.DataFrame): Dataset to preprocess
    """
    return x_train, y_train, x_test, y_test


# <-------- Stop implementing your data preprocessing here -------->


if __name__ == "__main__":
    # Load and prepare data
    df = load_raw_dataset()
    df = preprocess_dataframe(df)

    # Get the X and y
    x = df.drop(columns=["Churn"]).to_numpy()
    y = df["Churn"].to_numpy()

    # Split
    x_train, x_test, y_train, y_test = split_data(x, y)

    # Preprocess
    x_train, y_train, x_test, y_test = preprocess_data(x_train, y_train, x_test, y_test)

    # Train
    model = CustomModel()
    model.train(x_train, y_train)

    # Evaluate
    train_f1 = calculate_f1_score(model, x_train, y_train)
    test_f1 = calculate_f1_score(model, x_test, y_test)

    print("=" * 35)
    print("       Model Performance Report")
    print("=" * 35)
    print(f"  Train F1 Score : {train_f1:.4f}")
    print(f"  Test  F1 Score : {test_f1:.4f}")
    print("=" * 35)
