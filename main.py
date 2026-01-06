from preprocess import load_images
from model import train_svm
from evaluate import evaluate_model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def main():
    print("Loading images from train folder...")
    X, y = load_images("dataset/train")

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training SVM model...")
    model = train_svm(X_train, y_train)

    accuracy, report = evaluate_model(model, X_test, y_test)

    print("\nSVM Cat vs Dog Classification Results")
    print("-----------------------------------")
    print(f"Accuracy: {accuracy:.2f}")
    print("\nClassification Report:\n")
    print(report)

if __name__ == "__main__":
    main()
