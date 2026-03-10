import pandas as pd

def preprocess_data(df):

    # remove duplicates
    df.drop_duplicates(inplace=True)

    # feature engineering
    df["car_age"] = 2024 - df["year"]

    df.drop("year", axis=1, inplace=True)

    # encode categorical variables
    df = pd.get_dummies(df, drop_first=True)

    return df