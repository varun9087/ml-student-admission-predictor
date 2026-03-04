import pickle
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from preprocess import load_data, preprocess_data, split_data, scale_features


def evaluate():

    # Load dataset
    df = load_data("data/admission_data.csv")

    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train, X_test, scaler = scale_features(X_train, X_test)

    # Load trained model
    with open("models/logistic_model.pkl", "rb") as f:
        model = pickle.load(f)

    # Predictions
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True)
    plt.title("Confusion Matrix")
    plt.show()

    # Classification report
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    evaluate()