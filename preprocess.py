import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


def load_raw_dataset() -> pd.DataFrame:
    """Load the initial dataset

    Returns:
        pd.DataFrame: Loaded dataset
    """
    df = pd.read_csv("data/customer_churn_train.csv")
    df = df.drop(columns=["CustomerID"])
    df = df[df["Churn"].notna()]
    df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
    df["Subscription Type"] = df["Subscription Type"].map(
        {"Basic": 0, "Standard": 1, "Premium": 2}
    )
    df["Contract Length"] = df["Contract Length"].map(
        {"Monthly": 0, "Quarterly": 1, "Annual": 2}
    )
    return df


def split_data(
    x: np.ndarray, y: np.ndarray, train_size: float = 0.5, random_state: int = 42
) -> tuple:
    """Split dataset into train and test set

    Args:
        x (np.ndarray): numpy array of shape (rows, cols)
        y (np.ndarray): numpy array of shape (rows,)
        train_size (float, optional): Fraction served as training data
        random_state (int, optional): Random state for train and test split. Defaults to 42.

    Returns:
        List of train, test inputs and features
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=train_size, random_state=random_state
    )
    return x_train, x_test, y_train, y_test


def calculate_f1_score(model: any, x: np.ndarray, y_true: np.ndarray) -> float:
    """Calculate F1 score of the model

    Args:
        model (any): Any class that has .predict() function
        x (np.ndarray): input features of shape (rows, cols)
        y_true (np.ndarray): true outpurs of shape (rows, cols)

    Returns:
        F1 score of the model
    """
    y_pred = model.predict(x)
    return f1_score(y_true, y_pred)
