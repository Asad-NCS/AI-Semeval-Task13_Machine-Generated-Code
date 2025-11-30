from sklearn.linear_model import LogisticRegression

class LogRegModel:
    
    def __init__(self, max_iter=2000, n_jobs=-1):
        self.model = LogisticRegression(max_iter=max_iter, n_jobs=n_jobs)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

# fit-> Learns weights for each of the 20,000 
#features
#Finds the decision boundary between human and
# machine code

'''
predict:
Makes predictions on new code
X: feature matrix (TF-IDF vectors)
Returns: array of predictions (0 or 1)
'''