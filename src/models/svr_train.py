""" Train SVR baseline on features.csv (paper baseline). Saves scaler and model to disk. """
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import joblib

def train_svr(features_csv, out_prefix):
    df = pd.read_csv(features_csv)

    # drop rows with missing features
    df = df.dropna(subset=['WTR','WHpR','WHdR','HpHdR','Area','bmi'])

    X = df[['WTR','WHpR','WHdR','HpHdR','Area']].values
    y = df['bmi'].values

    # split by subject to avoid leakage
    groups = df['subject_id'].values
    gss = GroupShuffleSplit(n_splits=1, train_size=0.67, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)

    # Grid search for SVR hyperparams
    param_grid = {
        'C':[1,10,100],
        'gamma':['scale', 0.01, 0.1],
        'epsilon':[0.1,0.5,1.0]
    }
    svr = SVR(kernel='rbf')
    grid = GridSearchCV(
        svr, param_grid,
        scoring='neg_mean_absolute_error',
        cv=3, verbose=1, n_jobs=-1
    )
    grid.fit(Xtr, y_train)

    best = grid.best_estimator_
    print("Best params:", grid.best_params_)

    # evaluate
    preds = best.predict(Xte)
    mae = mean_absolute_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds)
    print("Test MAE:", mae, "MAPE:", mape)

    joblib.dump(scaler, out_prefix + '_scaler.joblib')
    joblib.dump(best, out_prefix + '_svr.joblib')
    print("Saved scaler & model to", out_prefix + "_*.joblib")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features_csv', required=True)
    parser.add_argument('--out_prefix', default='models/svr_baseline')
    args = parser.parse_args()
    train_svr(args.features_csv, args.out_prefix)
