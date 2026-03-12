import pandas as pd
import numpy as np

def load_data():

    df = pd.read_csv("master_data_2026.csv")

    return df


def compute_returns(df):

    returns = df.select_dtypes(include=np.number).pct_change()

    returns = returns.fillna(0)

    return returns


def sharpe_ratio(returns):

    mean = returns.mean().mean()

    std = returns.std().mean()

    sharpe = mean / (std + 1e-9) * np.sqrt(252)

    return sharpe


def main():

    print("Institutional Alpha Engine v13")

    df = load_data()

    returns = compute_returns(df)

    sharpe = sharpe_ratio(returns)

    print("Rows:", len(df))
    print("Estimated Sharpe:", sharpe)


if __name__ == "__main__":

    main()