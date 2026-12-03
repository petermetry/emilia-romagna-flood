"""Model selection for the human-in-the-loop classifier, using ONLY the hand-labelled training points.

Repeated stratified 5-fold CV over the 99 training points (weak-label pixels always in the training set).
The reference sample used for accuracy assessment is never touched here.
Run from the project root after `python -m emiliaflood` has cached the imagery (~10 min).
"""
import sys, numpy as np, pandas as pd, tomllib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,'src')
from emiliaflood import stac, features, water
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
cfg=tomllib.load(open('config.toml','rb'))
post,_=stac.load_stack('data/cache/post_event.tif'); valid=post.pop('valid')>0.5
aux,_=stac.load_stack('data/cache/pre_event_water.tif'); dem,_=stac.load_stack('data/cache/dem.tif')
ix=features.indices(post); terr=features.terrain(np.nan_to_num(dem['elevation']),20,2000)
pre_m=features.nd(aux['pre_green'],aux['pre_swir16'])
change={"pre_nir":aux["pre_nir"],"pre_swir16":aux["pre_swir16"],"pre_mndwi":pre_m,"d_mndwi":ix["mndwi"]-pre_m,"d_swir16":post["swir16"]-aux["pre_swir16"]}
spec={b:post[b] for b in cfg['stac']['bands']}|ix
labels=water.weak_labels(ix,valid,cfg['water'])
tp=pd.read_csv('results/training/training_points.csv').merge(pd.read_csv('labels/training_points.csv'),on='point_id')
rng=np.random.default_rng(0)
widx=np.concatenate([rng.choice(np.flatnonzero((labels==c).ravel()),20000,replace=False) for c in (0,1)])
hidx=np.ravel_multi_index((tp.row.values,tp.col.values),valid.shape); yh=tp.post_water.values
# baselines on the human points
base = ((ix["mndwi"].ravel()[hidx] > 0) == yh).mean()
print(f"human-point accuracy of MNDWI > 0: {base:.3f}")
rows = [{"features": "MNDWI > 0 (no training)", "weight": None, "human_cv_accuracy": base}]
for fname,feats in [('spectral',spec),('spectral+change',spec|change),('spectral+change+terrain',spec|change|terr)]:
    X_all=np.stack([feats[k] for k in feats],-1).reshape(-1,len(feats))
    Xw,yw=X_all[widx],labels.ravel()[widx]
    Xh=X_all[hidx]
    for w in [0,5,20,50,200]:
        accs=[]
        for rep in range(3):
            for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(Xh,yh):
                X=np.vstack([Xw,Xh[tr]]); y=np.concatenate([yw,yh[tr]]); sw=np.concatenate([np.ones(len(yw)),np.full(len(tr),max(w,1e-9))])
                if w==0: X,y,sw=Xw,yw,np.ones(len(yw))
                m=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=31,l2_regularization=1.0,random_state=0).fit(X,y,sample_weight=sw)
                accs.append((m.predict(Xh[te])==yh[te]).mean())
        rows.append({"features": fname, "weight": w, "human_cv_accuracy": float(np.mean(accs))})
        print(f'{fname:26s} w={w:4d}  human-CV acc {np.mean(accs):.3f}')

pd.DataFrame(rows).to_csv("results/training/tuning.csv", index=False, float_format="%.3f")
