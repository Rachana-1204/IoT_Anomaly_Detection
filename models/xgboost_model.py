import xgboost as xgb


def build_xgboost():
    """
    XGBoost classifier for final DDoS vs Normal classification.
    """

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )

    return model
