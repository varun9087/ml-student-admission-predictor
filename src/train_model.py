import pickle
from sklearn.linear_model import LogisticRegression

from preprocess import load_data, preprocess_data, split_data, scale_features


def train():

    # Load dataset
    df = load_data("data/admission_data.csv")

    # Preprocess
    X, y = preprocess_data(df)

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Scale
    X_train, X_test, scaler = scale_features(X_train, X_test)

    # Train model
    model = LogisticRegression()

    model.fit(X_train, y_train)

    # Save model
    with open("models/logistic_model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Model trained and saved!")

    return model, X_test, y_test


if __name__ == "__main__":
    train()