import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np
from econml.metalearners import TLearner
from sklearn.linear_model import LinearRegression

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

def ates(ds):
    true_ate = ds.ite.mean()

    df = ds.x.copy()
    df['T'] = ds.t
    df['Y'] = ds.y

    naive_ate = (df.loc[df['T'] == 1]['Y']).mean() - (df.loc[df['T'] == 0]['Y']).mean()
    propensity_scores = propensity(df.drop(columns=['Y', 'T']), df['T'])
    IPW_eps = IPW(propensity_scores, df.drop(columns=['Y', 'T']), df['T'])
    mean_treated_e = np.average(df.loc[df['T']==1, 'Y'], weights=IPW_eps[df['T']==1])
    mean_control_e = np.average(df.loc[df['T']==0, 'Y'], weights=IPW_eps[df['T']==0])
    ATE_IPW_e = mean_treated_e - mean_control_e
    IPW_tps = IPW(ds.e, df.drop(columns=['Y', 'T']), df['T'])
    mean_treated_t = np.average(df.loc[df['T']==1, 'Y'], weights=IPW_tps[df['T']==1])
    mean_control_t = np.average(df.loc[df['T']==0, 'Y'], weights=IPW_tps[df['T']==0])
    ATE_IPW_t = mean_treated_t - mean_control_t
    t_l = TLearner(models=LinearRegression())
    t_l.fit(Y=df['Y'], T=df['T'], X=df.drop(columns=['Y', 'T']))
    tl_cate = t_l.effect(df.drop(columns=['Y', 'T']))
    tl_ate = tl_cate.mean()
    return {'true_ate' : true_ate, 'naive_ate' : naive_ate, 'ATE_IPW_e' : ATE_IPW_e, 'ATE_IPW_t':ATE_IPW_t, 'tl_ate':tl_ate}

def errors(results_df, method):
    errors = results_df[method] - results_df['true_ate']
    errors_2 = errors**2
    bias = errors.mean()
    rmse = np.sqrt(errors_2.mean())
    return bias, rmse

def calculate_metrics(results_df):
    metrics = []
    for i in results_df.drop(columns=['true_ate', 'sample_seed']).columns:
        bias, rmse = errors(results_df, i)
        metrics.append({'method' : i,'bias':bias, 'rmse':rmse})
    return metrics