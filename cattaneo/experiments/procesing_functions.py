import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np
from econml.metalearners import TLearner
from sklearn.linear_model import LinearRegression
from scipy.stats import wasserstein_distance
from scipy.stats.contingency import association
from scipy.special import logit, expit
from scipy.optimize import brentq
if __package__:
    from .plots_parameters import color_for_true, palette, set_plot_style
else:
    from plots_parameters import color_for_true, palette, set_plot_style
import networkx as nx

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

def ates(ds, hidden = None, treatment=None, outcome=None, categorical=None, diagnostics=False):
    if isinstance(ds, pd.DataFrame):
        true_ate = np.nan
        X = ds.drop(columns=[treatment,outcome])
        if categorical is not None:
            categorical = [col for col in categorical if col in X.columns]
        df = pd.get_dummies(X, columns=categorical,prefix_sep='=',drop_first=True,dtype=int)
        df['T'] = ds[treatment]
        df['Y'] = ds[outcome]

    else:
        true_ate = ds.ite.mean()
        df = ds.x_onehot()
        base_columns = [
            col for col in df.columns
            if col.endswith('=0')
        ]
        df = df.drop(columns=base_columns)
        df['T'] = ds.t
        df['Y'] = ds.y

    if hidden is not None:
        if isinstance(hidden, str):
            matches = [s for s in df.columns if (s.startswith(f'{hidden}=') or (s==hidden))]
            df = df.drop(columns=matches)
        else:
            for i in hidden:
                matches = [s for s in df.columns if (s.startswith(f'{i}=') or (s == i))]
                df = df.drop(columns=matches)

    naive_ate = (df.loc[df['T'] == 1]['Y']).mean() - (df.loc[df['T'] == 0]['Y']).mean()
    propensity_scores = propensity(df.drop(columns=['Y', 'T']), df['T'])
    IPW_eps = IPW(propensity_scores, df.drop(columns=['Y', 'T']), df['T'])
    mean_treated_e = np.average(df.loc[df['T']==1, 'Y'], weights=IPW_eps[df['T']==1])
    mean_control_e = np.average(df.loc[df['T']==0, 'Y'], weights=IPW_eps[df['T']==0])
    ATE_IPW_e = mean_treated_e - mean_control_e
    if not isinstance(ds, pd.DataFrame):
        IPW_tps = IPW(ds.e, df.drop(columns=['Y', 'T']), df['T'])
        mean_treated_t = np.average(df.loc[df['T']==1, 'Y'], weights=IPW_tps[df['T']==1])
        mean_control_t = np.average(df.loc[df['T']==0, 'Y'], weights=IPW_tps[df['T']==0])
        ATE_IPW_t = mean_treated_t - mean_control_t
    else:
        ATE_IPW_t = np.nan
    t_l = TLearner(models=LinearRegression())
    t_l.fit(Y=df['Y'], T=df['T'], X=df.drop(columns=['Y', 'T']))
    tl_cate = t_l.effect(df.drop(columns=['Y', 'T']))
    tl_ate = tl_cate.mean()
    if diagnostics:
        return {'true_ate': true_ate, 'naive_ate': naive_ate, 'ATE_IPW_e': ATE_IPW_e, 'ATE_IPW_t': ATE_IPW_t,
                'tl_ate': tl_ate}, propensity_scores, IPW_eps, df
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

def OVL(ds, bins=30):
    treated = ds.t.mean()
    extreme_ps = ((ds.e < 0.1) | (ds.e > 0.9)).mean()
    ps_mean = ds.e.mean()
    ps_std = ds.e.std()

    hist_0, edges_0 = np.histogram(ds.e[ds.t == 0], bins=bins, range=(0, 1), density=True)
    hist_1, _ = np.histogram(ds.e[ds.t == 1], bins=edges_0, density=True)

    min_dens = np.minimum(hist_0, hist_1)
    widths = np.diff(edges_0)
    ovl = (min_dens * widths).sum()
    corr_e_mu0 = np.corrcoef(ds.e, ds.mu0)[0,1]
    return {'ovl':ovl, 'treated':treated, 'extreme_ps':extreme_ps, 'ps_mean':ps_mean,
            'ps_std':ps_std,'corr_e_mu0':corr_e_mu0}

def OVL_real( T, propensity, bins=30):
    treated = T.mean()
    extreme_ps = ((propensity < 0.1) | (propensity > 0.9)).mean()
    ps_mean = propensity.mean()
    ps_std = propensity.std()

    hist_0, edges_0 = np.histogram(propensity[T == 0], bins=bins, range=(0, 1), density=True)
    hist_1, _ = np.histogram(propensity[T == 1], bins=edges_0, density=True)

    min_dens = np.minimum(hist_0, hist_1)
    widths = np.diff(edges_0)
    ovl = (min_dens * widths).sum()
    return {'ovl':ovl, 'treated':treated, 'extreme_ps':extreme_ps, 'ps_mean':ps_mean,
            'ps_std':ps_std}

def corr_ratio(a,b, df):
    data = df[[a,b]].dropna()

    group_means = data.groupby(a)[b].mean()
    group_size = data.groupby(a)[b].size()
    total_mean = data[b].mean()

    numenator = (group_size * (group_means - total_mean)**2).sum()
    denominator = ((data[b] - total_mean)**2).sum()
    if denominator == 0:
        return 0
    else:
        return np.sqrt(numenator/denominator)

def wasserstein_distances(ds, numeric_cols, categorical_cols, binary_cols):
    real_corr = [0.48280635, 0.74280876, 0.43667716, 0.16846129, 0.34668421,
                 0.32672802, 0.39330387, 0.65315701, 0.21344526, 0.00814917,
                 0.06166186, 0.4466547, 0.16587892, 0.27900056, 0.26422808,
                 0.22011004, 0.04083286, 0.02817496, 0.01587852, 0.11000583,
                 0.76102937]
    real_corr_cramer = [1.36206088e-01, 1.45169261e-01, 2.18904868e-02, 8.75827143e-02,
                        1.44078115e-02, 3.93848131e-01, 4.64958912e-01, 3.36563762e-01,
                        3.83123957e-02, 7.24224569e-01, 3.62202297e-01, 7.09200824e-04,
                        8.18458312e-03, 4.92910738e-02, 4.75352219e-03, 1.01092793e-01,
                        5.50173828e-02, 2.88112850e-01, 3.59845665e-03, 3.61219650e-03,
                        1.37680639e-02, 4.40825134e-02, 1.02136281e-01, 5.12849823e-02,
                        1.09093113e-02, 7.08150865e-04, 1.29446577e-01, 1.15105060e-01,
                        7.54301757e-02, 6.29653285e-02, 3.91758733e-02, 9.68038002e-02,
                        9.40120604e-02, 1.24094990e-01, 4.65423085e-02, 7.12511101e-02,
                        5.88781701e-02, 1.54509206e-02, 5.08511338e-02, 8.52561018e-01,
                        2.65339502e-01, 5.68366087e-02, 2.87455219e-01, 5.89214687e-02,
                        5.37378772e-02]
    real_corr_cr = [0.44585999, 0.35488877, 0.44463482, 0.4516645 , 0.2572499 ,
       0.06475284, 0.03420672, 0.1120125 , 0.14374849, 0.06988665,
       0.13047298, 0.06125645, 0.00746205, 0.04883433, 0.1251978 ,
       0.15774295, 0.07900434, 0.14670178, 0.04938701, 0.01044344,
       0.05045186, 0.02419052, 0.08134279, 0.02004851, 0.01461113,
       0.03539689, 0.00716798, 0.05110124, 0.0243547 , 0.03597907,
       0.02475574, 0.05095685, 0.06345331, 0.01043396, 0.06544634,
       0.17361302, 0.02393868, 0.082154  , 0.00411809, 0.01144773,
       0.09588017, 0.13992076, 0.15620867, 0.17028238, 0.16727684,
       0.178662  , 0.24638143, 0.01231491, 0.10498158, 0.18496745,
       0.19963855, 0.2794837 , 0.32301818, 0.24902518, 0.00341883,
       0.0870853 , 0.25082753, 0.27922197, 0.2461391 , 0.28740644,
       0.55671269, 0.03619604, 0.13177977, 0.03793145, 0.05321107,
       0.04898088, 0.0371759 , 0.0388685 , 0.05344802, 0.05366389]
    corr = ds.x[numeric_cols].corr(
        method="spearman"
    )
    rows, cols = np.triu_indices(corr.shape[0], k=1, m=corr.shape[1])
    corr_values = np.abs(corr.to_numpy()[rows, cols])
    spearmans_dist = wasserstein_distance(
        real_corr,
        corr_values
    )

    cramer_matrix = pd.DataFrame(index=binary_cols.union(categorical_cols), columns=binary_cols.union(categorical_cols),
                                 dtype=float)
    for i in cramer_matrix.index:
        for j in cramer_matrix.columns:
            a = association(pd.crosstab(ds.x[i], ds.x[j]), method='cramer')
            cramer_matrix.loc[i, j] = a
    rows, cols = np.triu_indices(cramer_matrix.shape[0], k=1)
    cm_values = np.abs(cramer_matrix.to_numpy()[rows, cols])
    cramer_dist = wasserstein_distance(
        real_corr_cramer,
        cm_values
    )

    ratio_matrix = pd.DataFrame(index=binary_cols.union(categorical_cols), columns=numeric_cols, dtype=float)
    for i in ratio_matrix.index:
        for j in ratio_matrix.columns:
            a = corr_ratio(i, j, ds.x)
            ratio_matrix.loc[i, j] = a
    rm_values = ratio_matrix.to_numpy().ravel()
    rm_dist = wasserstein_distance(
        real_corr_cr,
        rm_values
    )
    return {'spearmans_dist':spearmans_dist, 'cramer_dist':cramer_dist, 'rm_dist':rm_dist}

def get_propensity(ds_base, cfg_base, confounding):
    target = ds_base.e.mean()
    z = (logit(ds_base.e) - logit(cfg_base.treatment.propensity)) / cfg_base.treatment.confounding
    ps = expit(logit(cfg_base.treatment.propensity) + cfg_base.treatment.confounding * z)
    def difference(p):
        ps = expit(logit(p) + confounding * z)
        return ps.mean() - target
    return brentq(difference, 0.000001, 0.999999)

def skeleton_metrics(true_edges, new_edges):
    TP = true_edges & new_edges
    FP = new_edges - true_edges
    FN = true_edges - new_edges

    precision = len(TP) / (len(TP) + len(FP))
    recall = len(TP) / (len(TP) + len(FN))
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1

def edges(graph):
    edges = []
    for edge in graph.getEdges():
        edges.append(tuple(sorted([str(edge.getNode1().getName()),str(edge.getNode2().getName())])))
    return set(edges)

def get_edges(graph):
    directed = set()
    undirected = set()
    for edge in graph.getEdges():
        node1 = str(edge.getNode1().getName())
        node2 = str(edge.getNode2().getName())

        end1 = str(edge.getEndpoint1())
        end2 = str(edge.getEndpoint2())
        if end1 == "ARROW" and end2 == "TAIL":
            directed.add((node2,node1))
        elif end2 == "ARROW" and end1 == "TAIL":
            directed.add((node1,node2))
        elif end1 == "TAIL" and end2 == "TAIL":
            undirected.add(tuple(sorted([node1, node2])))
    return directed, undirected

def group_edges(directed, undirected, true):
    true_skeleton = {
    tuple(sorted([u, v])) for u, v in true
    }
    correct = true & directed
    reversed = {
    (u, v) for u, v in directed
    if (v, u) in true
    }
    unoriented = undirected & true_skeleton
    false_directed = directed - correct - reversed
    false_undirected = undirected - true_skeleton
    skeleton = {
        tuple(sorted([u, v])) for u, v in directed
    } | undirected
    missing = {
        (u,v) for u, v in true
        if tuple(sorted([u, v])) not in skeleton
    }
    return correct, reversed, unoriented, false_directed, false_undirected, missing

def draw_graph(scm_8_base, G_true, groups, ax, pos):
    roles = dict(zip(scm_8_base.graph.node_names, scm_8_base.graph.roles_effective))
    roles['t'] = 'treatment'
    roles['y'] = 'outcome'
    role_colors = {
        'confounder': palette[0],
        'predictor': palette[1],
        'noise': palette[2],
        'treatment': 'orange',
        'outcome': 'green'
    }

    nx.draw_networkx_nodes(G_true, pos, node_color=[role_colors[roles[node]] for node in G_true.nodes], ax=ax)
    nx.draw_networkx_labels(G_true, pos, ax=ax)
    correct, reversed, unoriented, false_directed, false_undirected, missing = groups
    nx.draw_networkx_edges(G_true, pos,edgelist=list(correct), edge_color='green', arrows=True, ax=ax)
    nx.draw_networkx_edges(G_true, pos,edgelist=list(reversed), edge_color='orange', arrows=True, ax=ax)
    nx.draw_networkx_edges(G_true, pos,edgelist=list(unoriented), edge_color='blue', arrows=False, ax=ax)
    nx.draw_networkx_edges(G_true, pos,edgelist=list(false_directed), edge_color='red', arrows=True, ax=ax)
    nx.draw_networkx_edges(G_true, pos,edgelist=list(false_undirected), edge_color='red', arrows=False, ax=ax)
    nx.draw_networkx_edges(G_true, pos,edgelist=list(missing), edge_color='gray', arrows=True, style='dashed', ax=ax, alpha=0.4)

    ax.set_axis_off()

def weight_characteristics(w, T):
    w_1 = w[T == 1]
    w_0 = w[T == 0]

    ess_1 = w_1.sum()**2 / (w_1**2).sum()
    ess_0 = w_0.sum()**2 / (w_0**2).sum()

    return {'mean' : w.mean(), 'max' : w.max(), 'p99' : w.quantile(0.99),
            'ESS_1'  : ess_1, 'ESS_0' : ess_0, 'ESS1_ratio' : ess_1 / len(w_1),
            'ESS0_ratio' : ess_0 / len(w_0)}

def smd(X,T,w=None):
    x_1 = X[T == 1]
    x_0 = X[T == 0]

    denominator = np.sqrt((x_1.var() + x_0.var()) / 2)
    if w is None:
        return abs(x_1.mean() - x_0.mean()) / denominator
    else:
        return abs(np.average(x_1, weights=w[T==1]) - np.average(x_0, weights=w[T==0])) / denominator

def draw_real_graph(G, directed, undirected, ax, pos):
    roles = {node: 'covariate' for node in G.nodes}
    roles['mbsmoke'] = 'treatment'
    roles['bweight'] = 'outcome'
    role_colors = {
        'covariate': palette[2],
        'treatment': 'orange',
        'outcome': 'green'
    }

    nx.draw_networkx_nodes(G, pos, node_color=[role_colors[roles[node]] for node in G.nodes], node_size=1500, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, ax=ax)
    nx.draw_networkx_edges(G, pos,edgelist=list(directed), edge_color='gray', arrows=True,node_size=1500, ax=ax, arrowstyle='-|>',)
    nx.draw_networkx_edges(G, pos,edgelist=list(undirected), edge_color=palette[1], arrows=False,node_size=1500, ax=ax)
    ax.set_axis_off()