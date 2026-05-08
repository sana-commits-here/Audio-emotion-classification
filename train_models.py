import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB

def train():
    # 1. Load Data
    if not os.path.exists('X_data.npy') or not os.path.exists('Y_data.npy'):
        print("Error: Data files not found. Run data_loader.py first!")
        return

    print("Loading data...")
    X = np.load('X_data.npy')
    y = np.load('Y_data.npy')
    
    # 2. Split Data (80% Train, 20% Test)
    # This separates data the model learns from vs. data we test it with
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Define Models (As per your slides)
    models = {
        "SVM": SVC(kernel='rbf', probability=True),
        "Random Forest": RandomForestClassifier(n_estimators=100),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "MLP (Neural Net)": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500),
        "Naive Bayes": GaussianNB()
    }
    
    best_model = None
    best_acc = 0.0
    best_name = ""
    
    print(f"\nTraining on {len(X_train)} samples, Testing on {len(X_test)} samples...")
    print("-" * 40)
    
    # 4. Train Loop
    for name, model in models.items():
        print(f"Training {name}...")
        try:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            acc = accuracy_score(y_test, pred)
            print(f"  -> Accuracy: {acc*100:.2f}%")
            
            if acc > best_acc:
                best_acc = acc
                best_model = model
                best_name = name
        except Exception as e:
            print(f"  -> Error training {name}: {e}")

    # 5. Save Best Model
    print("-" * 40)
    if best_model:
        print(f"🏆 Winner: {best_name} with {best_acc*100:.2f}% accuracy")
        joblib.dump(best_model, 'best_model.pkl')
        print("Model saved to 'best_model.pkl'")
    else:
        print("No model was trained successfully.")

if __name__ == "__main__":
    train()