#!/usr/bin/env python3
"""Binary target-surface-existence benchmark on one contiguous current-space block.

Region (contiguous, contains both classes):
  training : PF 2..5, HW 1.5..4, IVF -100..-60, OVF -50..-30 kA
  internal : 20% hold-out inside training region
  extrap   : PF 2..5, HW 0..1.5, same IVF/OVF ranges

Models:
  - Bayesian logistic regression with quadratic current features (Laplace)
  - GP classification with RBF kernel (Laplace approximation)

Output: tests/existence_classifier_benchmark.md
"""
from pathlib import Path
import json
import numpy as np
import h5py
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from scipy.linalg import cho_factor, cho_solve

BASE = Path(__file__).resolve().parent.parent
H5 = BASE/'tests/h1_full_scan/scan_all_pm100_n65536_res01.h5'
OUT = BASE/'tests/existence_classifier_benchmark.md'
BOX_LO = np.array([0.,0.,-120.,-60.]); BOX_HI = np.array([10.,10.,-40.,-20.])
TR = dict(pf=(2.,5.), hw=(1.5,4.), ivf=(-100.,-60.), ovf=(-50.,-30.))
EX = dict(pf=(2.,5.), hw=(0.,1.5), ivf=(-100.,-60.), ovf=(-50.,-30.))


def in_box(X, b):
    return ((X[:,0]>=b['pf'][0])&(X[:,0]<b['pf'][1])
            &(X[:,1]>=b['hw'][0])&(X[:,1]<b['hw'][1])
            &(X[:,2]>=b['ivf'][0])&(X[:,2]<b['ivf'][1])
            &(X[:,3]>=b['ovf'][0])&(X[:,3]<b['ovf'][1]))


def load():
    with h5py.File(H5) as f:
        S = f['samples'][:] / 1e3
        sc = {k: f['scalars'][k][:] for k in f['scalars']}
        pr = {k: f['profile'][k][:] for k in f['profile']}
    X = S[:,1:5]
    y = np.zeros(len(X), dtype=np.int8)
    for i in range(len(X)):
        if not (np.isfinite(sc['lcfs_a'][i]) and sc['lcfs_a'][i] > .10):
            continue
        m = np.isfinite(pr['a'][i]) & np.isfinite(pr['eps'][i]) & (pr['eps'][i] > 0)
        aa = pr['a'][i][m]
        if len(aa) >= 2 and aa.min() <= .10 <= aa.max():
            y[i] = 1
    return X, y


def norm(X):
    return 2*(X-BOX_LO)/(BOX_HI-BOX_LO)-1


def features(Z):
    cols = [np.ones(len(Z))]
    cols += [Z[:,i] for i in range(4)]
    cols += [Z[:,a]*Z[:,b] for a in range(4) for b in range(a,4)]
    return np.column_stack(cols)


def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    n1 = int(y.sum()); n0 = len(y)-n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p)+1)
    return float((ranks[y==1].sum() - n1*(n1+1)/2)/(n1*n0))


def metrics(y, p):
    y = np.asarray(y); p = np.clip(np.asarray(p),1e-9,1-1e-9)
    pred = p >= .5
    tp = int(np.sum(pred & (y==1))); fp=int(np.sum(pred&(y==0)))
    tn = int(np.sum((~pred)&(y==0))); fn=int(np.sum((~pred)&(y==1)))
    precision = tp/(tp+fp) if tp+fp else float('nan')
    recall = tp/(tp+fn) if tp+fn else float('nan')
    brier = float(np.mean((p-y)**2))
    ll = float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
    return dict(N=len(y), pos=int(y.sum()), neg=int(len(y)-y.sum()),
                accuracy=float(np.mean(pred==y)), auc=auc(y,p),
                precision=precision, recall=recall, brier=brier, logloss=ll,
                mean_p=float(p.mean()))


# ------------------------------------------------------------------ Bayesian logistic
def fit_logistic(F, y, alpha):
    def fun(w):
        z = F@w
        return float(np.sum(np.logaddexp(0,z)-y*z)+.5*alpha*w@w)
    def jac(w):
        p = expit(F@w)
        return F.T@(p-y)+alpha*w
    r = minimize(fun, np.zeros(F.shape[1]), jac=jac, method='L-BFGS-B',
                 options=dict(maxiter=500, ftol=1e-12, gtol=1e-8))
    w = r.x
    p = expit(F@w)
    H = F.T @ ((p*(1-p))[:,None] * F) + alpha*np.eye(F.shape[1])
    cov = np.linalg.inv(H)
    return w, cov

def pred_logistic(w, cov, F):
    mu = F@w
    var = np.einsum('ij,jk,ik->i', F, cov, F)
    return expit(mu/np.sqrt(1+np.pi*var/8))


# ------------------------------------------------------------------ GP classification
def sqdist(A,B):
    return np.sum(A*A,1)[:,None]+np.sum(B*B,1)[None,:]-2*A@B.T

def gp_train(X, y, ell, sf=1.0, jitter=1e-6, maxit=30):
    K = sf*sf*np.exp(-.5*sqdist(X,X)/(ell*ell)) + jitter*np.eye(len(X))
    f = np.zeros(len(X))
    for it in range(maxit):
        p = expit(f); W = np.maximum(p*(1-p),1e-8)
        b = W*f + y - p
        s = np.sqrt(W)
        A = np.eye(len(X)) + s[:,None]*K*s[None,:]
        L = cho_factor(A, lower=True)
        z = cho_solve(L, s*(K@b))
        a = b - s*z
        fn = K@a
        if np.max(np.abs(fn-f)) < 1e-8:
            f=fn; break
        f=fn
    p=expit(f); W=np.maximum(p*(1-p),1e-8); s=np.sqrt(W)
    A=np.eye(len(X))+s[:,None]*K*s[None,:]
    L=cho_factor(A, lower=True)
    alpha=np.linalg.solve(K, f)  # K^{-1} f
    return dict(K=K, alpha=alpha, W=W, s=s, L=L, f=f)

def gp_pred(m, Xs, X, ell, sf=1.0):
    Ks = sf*sf*np.exp(-.5*sqdist(Xs,X)/(ell*ell))
    mu = Ks @ m['alpha']
    v = cho_solve(m['L'], m['s'][:,None]*Ks.T)
    var = 1.0 - np.sum(v*v,axis=0)
    var = np.clip(var, 1e-12, None)
    return expit(mu/np.sqrt(1+np.pi*var/8))


def main():
    X,y = load()
    tr = in_box(X,TR); ex=in_box(X,EX)
    print('train region',tr.sum(),'pos',y[tr].sum(),'neg',tr.sum()-y[tr].sum())
    print('extrap region',ex.sum(),'pos',y[ex].sum(),'neg',ex.sum()-y[ex].sum())
    # stratified 80/20 internal split
    rng=np.random.default_rng(7)
    tr_idx=np.where(tr)[0]
    pos=tr_idx[y[tr_idx]==1]; neg=tr_idx[y[tr_idx]==0]
    rng.shuffle(pos); rng.shuffle(neg)
    npos=int(.8*len(pos)); nneg=int(.8*len(neg))
    fit_idx=np.r_[pos[:npos],neg[:nneg]]
    int_idx=np.r_[pos[npos:],neg[nneg:]]
    ex_idx=np.where(ex)[0]
    Z=norm(X); F=features(Z)
    # tune logistic alpha on training via 5-fold-ish simple split
    best=None
    for alpha in [0.03,0.1,0.3,1.,3.,10.]:
        # internal CV on fit_idx
        rng2=np.random.default_rng(11); idx=fit_idx.copy(); rng2.shuffle(idx)
        folds=np.array_split(idx,5); pp=np.full(len(y),np.nan)
        for k in range(5):
            te=folds[k]; trn=np.concatenate([folds[j] for j in range(5) if j!=k])
            w,c=fit_logistic(F[trn],y[trn],alpha); pp[te]=pred_logistic(w,c,F[te])
        sc=auc(y[idx],pp[idx])
        if best is None or sc>best[0]: best=(sc,alpha)
    _, alpha=best
    w,c=fit_logistic(F[fit_idx],y[fit_idx],alpha)
    p_train=pred_logistic(w,c,F[fit_idx])
    p_int=pred_logistic(w,c,F[int_idx])
    p_ex=pred_logistic(w,c,F[ex_idx])
    # GP: tune ell on a validation split of fit_idx
    rng3=np.random.default_rng(13); idx=fit_idx.copy(); rng3.shuffle(idx)
    nval=max(100,int(.2*len(idx))); val=idx[:nval]; trn=idx[nval:]
    best=None
    for ell in [0.3,0.5,0.8,1.2,1.8]:
        m=gp_train(Z[trn],y[trn],ell)
        pv=gp_pred(m,Z[val],Z[trn],ell)
        sc=auc(y[val],pv)
        print('GP ell',ell,'val AUC',sc)
        if best is None or sc>best[0]: best=(sc,ell)
    _,ell=best
    m=gp_train(Z[fit_idx],y[fit_idx],ell)
    g_train=gp_pred(m,Z[fit_idx],Z[fit_idx],ell)
    g_int=gp_pred(m,Z[int_idx],Z[fit_idx],ell)
    g_ex=gp_pred(m,Z[ex_idx],Z[fit_idx],ell)
    # metrics
    res={
      'logistic':{'alpha':alpha,'in_sample':metrics(y[fit_idx],p_train),'internal':metrics(y[int_idx],p_int),'extrap':metrics(y[ex_idx],p_ex)},
      'gp':{'ell':ell,'in_sample':metrics(y[fit_idx],g_train),'internal':metrics(y[int_idx],g_int),'extrap':metrics(y[ex_idx],g_ex)},
      'data':{'train_N':int(tr.sum()),'train_pos':int(y[tr].sum()),'train_neg':int(tr.sum()-y[tr].sum()),
              'fit_N':len(fit_idx),'internal_N':len(int_idx),'extrap_N':len(ex_idx),
              'extrap_pos':int(y[ex_idx].sum()),'extrap_neg':int(len(ex_idx)-y[ex_idx].sum())},
    }
    print(json.dumps(res,indent=2))
    with open(OUT,'w') as f:
        f.write('# Target-surface-existence benchmark\n\n')
        f.write('Contiguous region: training `PF 2-5, HW 1.5-4, IVF -100..-60, OVF -50..-30`; ')
        f.write('extrapolation `PF 2-5, HW 0-1.5, same IVF/OVF`. kA.\n\n')
        f.write('Internal = 20% stratified hold-out inside training region; in-sample = fitted training points.\n\n')
        f.write(f"Data: {res['data']}\n\n")
        f.write('## Metrics\n\n')
        f.write('| model | set | N | pos/neg | AUC | accuracy | precision | recall | Brier | logloss | mean p |\n')
        f.write('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
        for name,v in [('Bayesian logistic',res['logistic']),('GP classification',res['gp'])]:
            for subset in ['in_sample','internal','extrap']:
                m=v[subset]
                f.write(f"| {name} | {subset} | {m['N']} | {m['pos']}/{m['neg']} | {m['auc']:.4f} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['brier']:.4f} | {m['logloss']:.4f} | {m['mean_p']:.4f} |\n")
        f.write(f"\nLogistic alpha={res['logistic']['alpha']}; GP ell={res['gp']['ell']}.\n")
    print('saved',OUT)


if __name__=='__main__':
    main()
