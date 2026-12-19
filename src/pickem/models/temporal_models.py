from copy import deepcopy

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

def probabilities(model, first, reverse):
    n = len(first)
    both = model.predict_proba(np.concatenate((first, reverse)))[:, 1]
    return (both[:n] + 1 - both[n:]) / 2


def scale_probabilities(values, slope):
    p = np.clip(values, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-slope * np.log(p / (1 - p))))


def stats(labels, predictions):
    return {
        "log_loss": round(float(log_loss(labels, predictions, labels=[0, 1])), 6),
        "brier": round(float(brier_score_loss(labels, predictions)), 6),
        "accuracy": round(float(accuracy_score(labels, predictions >= 0.5)), 6),
    }


def fit_models(first, reverse, labels, fit, tune):
    x = np.concatenate((first[fit], reverse[fit]))
    y = np.concatenate((labels[fit], 1 - labels[fit]))
    validation_x = np.concatenate((first[tune], reverse[tune]))
    validation_y = np.concatenate((labels[tune], 1 - labels[tune]))
    scaler = StandardScaler().fit(x)
    standard_x = scaler.transform(x)
    linear = LogisticRegression(C=0.03, max_iter=300).fit(standard_x, y)
    tree = XGBClassifier(
        n_estimators=240, learning_rate=0.045, max_depth=3, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=8, eval_metric="logloss",
        early_stopping_rounds=20, n_jobs=4, random_state=42,
    ).fit(x, y, eval_set=[(validation_x, validation_y)], verbose=False)
    net = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.02, learning_rate_init=0.0007,
                        batch_size=128, random_state=42)
    tune_first, tune_reverse = scaler.transform(first[tune]), scaler.transform(reverse[tune])
    best_model, best_loss, best_epoch = None, np.inf, 0
    for epoch in range(1, 61):
        net.partial_fit(standard_x, y, classes=[0, 1])
        loss = log_loss(labels[tune], probabilities(net, tune_first, tune_reverse), labels=[0, 1])
        if loss < best_loss - 0.00005:
            best_model, best_loss, best_epoch = deepcopy(net), loss, epoch
        if epoch - best_epoch >= 8:
            break
    standardized = scaler.transform(first), scaler.transform(reverse)
    return {
        "logistic": probabilities(linear, *standardized),
        "xgboost": probabilities(tree, first, reverse),
        "mlp": probabilities(best_model, *standardized),
    }, {"mlp_epochs": best_epoch, "xgboost_trees": int(tree.best_iteration + 1)}


def calibrate_and_select(raw_predictions, labels, calibration):
    calibrated, slopes = {}, {}
    for name, values in raw_predictions.items():
        slopes[name] = float(min(
            np.linspace(0.5, 1.5, 101),
            key=lambda slope: log_loss(labels[calibration],
                                       scale_probabilities(values[calibration], slope),
                                       labels=[0, 1]),
        ))
        calibrated[name] = scale_probabilities(values, slopes[name])

    # Weight selection uses the calibration block exclusively.
    names = ("elo", "logistic", "xgboost", "mlp")
    matrix = np.stack([calibrated[name] for name in names])
    truth = labels[calibration]
    candidates = (
        (i, j, k, 10 - i - j - k)
        for i in range(11)
        for j in range(11 - i)
        for k in range(11 - i - j)
    )
    weights = np.asarray(min(
        candidates,
        key=lambda counts: log_loss(truth, np.asarray(counts) @ matrix[:, calibration] / 10,
                                    labels=[0, 1]),
    )) / 10
    calibrated["ensemble"] = weights @ matrix
    calibrated["equal_weight_blend"] = matrix.mean(axis=0)
    return calibrated, dict(zip(names, weights.tolist())), slopes
