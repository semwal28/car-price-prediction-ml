from sklearn.metrics import r2_score, mean_absolute_error

def evaluate(model, X_test, y_test):

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)

    print("R2 Score:", r2)
    print("MAE:", mae)