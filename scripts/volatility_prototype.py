# Prototype (not final): HAR-style next-day |return| forecast vs 22-day rolling mean, walk-forward from 2022-01-03.
import sys; sys.path.insert(0,"src")
import numpy as np, pandas as pd
from tfms.data import load_prices, TICKERS
from tfms.features import build_features, FEATURES
from tfms.backtest import walk_forward_splits
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
for t in TICKERS:
    p=load_prices(t); tb=build_features(p)
    r=p["Adj Close"].pct_change()
    tb["abs1"]=r.abs().shift(1).reindex(tb.index); tb["abs5"]=r.abs().rolling(5).mean().shift(1).reindex(tb.index); tb["abs22"]=r.abs().rolling(22).mean().shift(1).reindex(tb.index)
    tb["y"]=tb["target_ret"].abs(); tb=tb.dropna()
    i0=int(np.searchsorted(tb.index,pd.Timestamp("2022-01-03")))
    res={}
    base=tb["abs22"].iloc[i0:].values
    y=tb["y"].values
    for name,cols,m in [("har",["abs1","abs5","abs22"],LinearRegression()),("rf",FEATURES+["abs1","abs5","abs22"],RandomForestRegressor(300,min_samples_leaf=20,n_jobs=-1,random_state=0))]:
        pr=np.full(len(tb),np.nan); X=tb[cols].values
        for tr,te in walk_forward_splits(len(tb),i0,21):
            pr[te]=m.fit(X[tr],y[tr]).predict(X[te])
        res[name]=np.mean(np.abs(y[i0:]-pr[i0:]))
    res["roll22"]=np.mean(np.abs(y[i0:]-base))
    print(t,{k:round(v*100,4) for k,v in res.items()})
