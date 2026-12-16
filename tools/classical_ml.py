"""
Classical machine learning on frozen foundation-model features (+ the five risk factors), evaluated on the
same patient folds as the agent; plus the image-level vs patient-level split comparison (leakage test).

    python tools/classical_ml.py --features <dir with dinov2_b_448.npz, dinov3_b_448.npz>
    -> results/paper/v13/classical_ml.json
The feature files describe restricted images and stay private; only the summary JSON is kept in the repo.
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

C = ["Healthy", "Benign", "OPMD", "OCA"]


def models():
    import lightgbm as lgb
    import xgboost as xgb
    return {
        "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=4000)),
        "k-nearest neighbours": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
        "SVM (RBF)": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, probability=True, random_state=0)),
        "Random forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=0),
        "XGBoost": lambda: xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.8,
                                             colsample_bytree=0.3, reg_lambda=1.0, n_jobs=2, random_state=0,
                                             tree_method="hist"),
        "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                                               subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
                                               reg_lambda=1.0, n_jobs=2, random_state=0, verbose=-1),
    }


def evaluate(X, y, folds, make):
    prob = np.zeros((len(y), 4))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        m = make().fit(X[tr], y[tr]); prob[te] = m.predict_proba(X[te])
    pr = prob.argmax(1)
    return prob, dict(accuracy=float((pr == y).mean()), precision=float(precision_score(y, pr, average="macro")),
                      recall=float(recall_score(y, pr, average="macro")),
                      auc=float(roc_auc_score(y, prob, multi_class="ovr")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--oof", default="results/oral_cancer/dinov2_b_lora_meta_448")
    ap.add_argument("--out", default="results/paper/v13/classical_ml.json")
    a = ap.parse_args()
    ref = pd.concat([pd.read_csv(f) for f in glob.glob(f"{a.oof}/*/oof_predictions.csv")]).drop_duplicates("image_hash")
    fold_of = dict(zip(ref.image_hash, ref.fold))
    res = {"patient_level": {}, "leakage": {}}
    rng = np.random.default_rng(0)
    for path in sorted(glob.glob(os.path.join(a.features, "*.npz"))):
        name = os.path.basename(path).replace(".npz", "")
        z = np.load(path)
        X = np.hstack([z["feat"].astype(np.float32), z["meta"]])
        y = np.array([C.index(l) for l in z["label"]])
        folds = np.array([fold_of[h] for h in z["image_hash"]])
        pats = z["patient_hash"]
        up = np.unique(pats); idx = {p: np.where(pats == p)[0] for p in up}
        B = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(500)]
        res["patient_level"][name] = {}
        for mname, make in models().items():
            t = time.time()
            prob, m = evaluate(X, y, folds, make)
            ok = prob.argmax(1) == y
            m["accuracy_ci"] = [float(np.percentile([ok[b].mean() for b in B], q)) for q in (2.5, 97.5)]
            m["seconds"] = round(time.time() - t, 1)
            res["patient_level"][name][mname] = m
            print(f"{name:14s} {mname:22s} acc {m['accuracy']:.3f} {np.round(m['accuracy_ci'],3)} prec {m['precision']:.3f} "
                  f"rec {m['recall']:.3f} auc {m['auc']:.3f} ({m['seconds']}s)", flush=True)
        # leakage: same features and models, photographs split at random instead of by patient
        img_folds = np.zeros(len(y), int)
        for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
            img_folds[te] = k
        res["leakage"][name] = {}
        for mname in ["Logistic regression", "k-nearest neighbours", "LightGBM"]:
            _, mi = evaluate(X, y, img_folds, models()[mname])
            mp = res["patient_level"][name][mname]
            res["leakage"][name][mname] = dict(image_split=mi, patient_split={k: mp[k] for k in ("accuracy", "auc")},
                                               inflation=mi["accuracy"] - mp["accuracy"])
            print(f"   leakage {mname:22s} image-split acc {mi['accuracy']:.3f} vs patient-split {mp['accuracy']:.3f}"
                  f"  (+{mi['accuracy'] - mp['accuracy']:.3f})", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
