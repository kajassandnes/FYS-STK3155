import numpy as np
from sklearn.tree import DecisionTreeRegressor

class GradientBoostClassifier:
    """Class for classifying images using gradient boosting."""
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=None):
        """The class take input variables: 

        n_estimators (int)    - number of trees
        learning rate (float) - weight of each tree
        max_depth (int)       - max allowed sequential splitting
        random_state (int)    - equal data when testing
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
    

    def fit(self, X, y):
        """Makes and stores decision trees from fitting training data"""
        y = np.asarray(y, dtype=int)
        self.n_classes = len(np.unique(y))
        Y = np.eye(self.n_classes)[y]

        F = np.zeros((X.shape[0], self.n_classes))  # initial guess
        self.trees_ = []

        for _ in range(self.n_estimators):
            P = self._softmax(F)
            trees_m = []

            for k in range(self.n_classes):
                residual = Y[:, k] - P[:, k]    # negative gradient of cross-entropy
                tree = DecisionTreeRegressor(   # creates empty tree
                    max_depth = self.max_depth,
                    random_state = self.random_state
                )
                tree.fit(X, residual)   # build trees from searching values that minimize the squared error
                F[:, k] += self.learning_rate * tree.predict(X)
                trees_m.append(tree)

            self.trees_.append(trees_m)
        
        return self
    

    def _softmax(self, F):
        """Turn scores into probabilities."""
        Z = F - F.max(axis=1, keepdims=True)
        exp_Z = np.exp(Z)

        return exp_Z / exp_Z.sum(axis=1, keepdims=True)


    def decision_function(self, X):
        """Builds scores to new data from saved trees."""
        F = np.zeros((X.shape[0], self.n_classes))
        for trees_m in self.trees_:
            for k, tree in enumerate(trees_m):
                F[:, k] += self.learning_rate * tree.predict(X)

        return F


    def predict_proba(self, X):
        return self._softmax(self.decision_function(X))


    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1)
