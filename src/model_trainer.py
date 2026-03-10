from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

def train_model(df):

    X = df.drop("selling_price", axis=1)
    y = df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor()

    model.fit(X_train, y_train)

    return model, X_test, y_test