from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train_model import train_model
from src.evaluate_model import evaluate
from src.save_model import save_model


data_path = "data/car_data.csv"

df = load_data(data_path)

df = preprocess_data(df)

model, X_test, y_test = train_model(df)

evaluate(model, X_test, y_test)

save_model(model, "models/car_price_model.pkl")