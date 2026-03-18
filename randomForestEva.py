from sklearn.metrics import accuracy_score, classification_report

class RandomForestEvaluator:
    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)
        acc = accuracy_score(self.y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        print("\nClassification Report:\n", classification_report(self.y_test, y_pred))
        #return y_pred
        return self.y_test, y_pred