import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class PREPROCESSING:

    def __init__(self,df):
        self.df = df

    def fill_bedrooms(self, df, ratio):
        df = df.copy()
        mask = df["total_bedrooms"].isna()
        df.loc[mask, "total_bedrooms"] = df.loc[mask, "total_rooms"] * ratio
        return df


    def standardization(self, df, sc):
        df = df.copy()

        categorical_columns = df.filter(like="ocean").columns
        numerical_columns = df.drop(columns=categorical_columns).columns

        df_scaled = pd.DataFrame(
            sc.transform(df[numerical_columns]),
            columns=numerical_columns,
            index=df.index
        )

        df_scaled = pd.concat(
            [df_scaled, df[categorical_columns]],
            axis=1
        )
        return df_scaled


    def preprocessing(self):
        df = self.df.copy()
        target = "median_house_value"

        # remove the capped house values
        df = df[df[target] <= 500_000]

        X = df.drop(columns=target)
        y = df[target]
        X = pd.get_dummies(X,dtype=int, columns=X.select_dtypes(str).columns, drop_first=True)
        X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=100)

        # learn the ratio from train only
        bedroom_ratio = (X_train["total_bedrooms"] / X_train["total_rooms"]).median()
    
        # apply the same ratio to both
        X_train = self.fill_bedrooms(X_train, bedroom_ratio)
        X_test = self.fill_bedrooms(X_test, bedroom_ratio)

        # fit the scaler on train only, then apply it to both
        numerical_columns = X_train.drop(columns=X_train.filter(like="ocean").columns).columns
        sc = StandardScaler().fit(X_train[numerical_columns])

        X_train_scaled = self.standardization(X_train, sc)
        X_test_scaled = self.standardization(X_test, sc)

        return X_train_scaled,X_test_scaled, y_train, y_test