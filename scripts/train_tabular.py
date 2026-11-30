"""Train tabular model. Owner: Adarsh Kumar."""
from deepforge.data import get_synthetic_tabular
from deepforge.models.tabular import XGBoostModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
def main():
    X, y = get_synthetic_tabular(); Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBoostModel(n_estimators=200, max_depth=6, learning_rate=0.1).fit(Xtr, ytr)
    print(f"Accuracy: {accuracy_score(yte, model.predict(Xte)):.4f}")
if __name__ == "__main__": main()
