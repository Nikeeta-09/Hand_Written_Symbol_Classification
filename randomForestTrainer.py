import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV 
import joblib

class RandomForestTrainer:
    def __init__(self, X_path='X.npy', y_path='y.npy'):
        self.X = np.load(X_path)
        self.y = np.load(y_path)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )

    def train(self):
        print("Training model...")
        self.model.fit(self.X_train, self.y_train)
        print("Training completed.")
    
    def optimize_model(self):
        '''param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'max_features': ['sqrt', 'log2']
        }'''
        param_grid = {
            'n_estimators': [100],
            'max_depth': [None, 10],
            'min_samples_split': [2],
            'max_features': ['sqrt']
}

        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid, cv=3, n_jobs=-1, verbose=3
        )
        print(" Optimizing Random Forest hyperparameters...")
        grid_search.fit(self.X_train, self.y_train)
        self.model = grid_search.best_estimator_
        print(" Best parameters found:", grid_search.best_params_)

    def save_model(self, path='random_forest_model.pkl'):
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")
