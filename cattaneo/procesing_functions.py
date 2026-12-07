import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

def propensity(X_model, T):
    ps_model = LogisticRegression(C=np.inf, max_iter=1000)
    ps_model.fit(X_model, T)
    propensity_score = ps_model.predict_proba(X_model)[:, 1]
    propensity_score = pd.Series(propensity_score, index=X_model.index)
    return propensity_score

def IPW(propensity_score, X_model, T):
    w = np.where(T == 1, 1 / propensity_score, 1 / (1 - propensity_score))
    w = pd.Series(w, index=X_model.index)
    return w