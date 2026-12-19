"""Roster-aware neural experiment for CS2 series and Swiss cards."""

import bisect
import json
from collections import Counter
from copy import deepcopy
from datetime import date, timedelta

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from pickem.models.temporal_features import CURRENT_MAPS, pregame_samples, stage_form_vectors, team_key
from pickem.models.temporal_models import calibrate_and_select, fit_models, scale_probabilities
from threadpoolctl import threadpool_limits

MODELS = ("baseline", "rank_net", "roster_net", "prior_vrs", "adaptive_net")


def mixture_weights(probs, labels, anchor):
    # Ten pseudo-observations regularize a small calibration sample.
    grid = [np.array([i, j, 4 - i - j]) / 4 for i in range(5) for j in range(5 - i)]

    def objective(weights):
        q = np.clip(probs @ weights, 1e-8, 1 - 1e-8)
        nll = -np.where(labels, np.log(q), np.log1p(-q)).sum()
        return nll + 10 * np.square(weights - anchor).sum()

    return min(grid, key=objective)


class Lineups:
    def __init__(self, path, aliases=None):
        aliases = aliases or {}
        mapping = {team_key(k): team_key(v) for k, v in aliases.items()}
        if len(mapping) != len(aliases) or any(not k or not v for k, v in mapping.items()):
            raise ValueError("Ranking aliases require unique non-empty names")
        self.published, self.asof, self.tables = [], [], []
        for entry in (json.loads(path.read_text(encoding="utf-8-sig")) if path else []):
            names = {}
            for name, *_ in entry["teams"]:
                raw = team_key(name)
                key = mapping.get(raw, raw)
                if names.setdefault(key, raw) != raw:
                    raise ValueError(f"Ranking alias collision on {entry['published']}: {names[key]} and {raw}")
            counts = Counter(team_key(row[0]) for row in entry["teams"])
            self.published.append(date.fromisoformat(entry["published"]))
            self.asof.append(date.fromisoformat(entry["as_of"]))
            if self.asof[-1] > self.published[-1]:
                raise ValueError("Ranking snapshot cannot be newer than its publication date")
            self.tables.append(
                {
                    mapping.get(team_key(name), team_key(name)):
                        (np.log(rank), points / 400, frozenset(p.casefold().strip() for p in players))
                    for name, rank, points, players in entry["teams"]
                    if counts[team_key(name)] == 1
                }
            )
        if self.published != sorted(self.published):
            raise ValueError("Rank snapshots must be sorted by publication date")

    def lookup(self, team, day, overrides):
        i = bisect.bisect_left(self.published, day) - 1
        if i < 0 or (day - self.asof[i]).days > 42 or team not in self.tables[i]:
            return None
        rank, points, registered = self.tables[i][team]
        players = overrides.get(team, registered)
        # Compare event overrides to the published five and each available prior month.
        months = [self.tables[k].get(team) for k in (i - 1, i - 2) if k >= 0]
        history = []
        changed = players != registered
        for j in range(2):
            old = months[j] if j < len(months) else None
            overlap = len(players & old[2]) if old else 5
            history.extend([overlap / 5, int(old is not None)])
            if j == 0 and old and overlap < 5:
                changed = True
        return [rank, points], history, players, changed


def neural(a, b, y, fit, tune):
    x = vstack((a[fit], b[fit]), format="csr")
    labels = np.r_[y[fit], 1 - y[fit]]
    net = MLPClassifier(
        hidden_layer_sizes=(48, 16, 8),
        alpha=0.1,
        batch_size=128,
        learning_rate_init=0.0007,
        random_state=42,
    )
    best_loss, best, best_epoch = np.inf, None, 0

    def predict(model, mask):
        return (
            model.predict_proba(a[mask])[:, 1] + 1 - model.predict_proba(b[mask])[:, 1]
        ) / 2

    for epoch in range(1, 51):
        net.partial_fit(x, labels, classes=[0, 1])
        loss = log_loss(y[tune], predict(net, tune), labels=[0, 1])
        if loss < best_loss - 0.0001:
            best_loss, best, best_epoch = loss, deepcopy(net), epoch
        if epoch - best_epoch >= 7:
            break
    return predict(best, np.arange(len(y))), best_epoch


def build(history, pairs, book, known, override_data, map_pool=CURRENT_MAPS):
    q = list(pairs.values())
    day = q[0].day
    history = [m for m in history if m.day < day]
    rows, vectors = pregame_samples(history, q, map_pool=map_pool)
    if known:
        if any(m.day >= day for m in known):
            raise ValueError("Confirmed series must predate the stage")
        vectors.update(stage_form_vectors(rows, known, q, map_pool))
    overrides = {}
    for row in override_data:
        if date.fromisoformat(row["published"]) >= q[0].day:
            raise ValueError("Roster confirmation must predate stage start.")
        players = frozenset(p.casefold().strip() for p in row["players"])
        team = team_key(row["team"])
        if (
            len(row["players"]) != 5
            or len(players) != 5
            or "" in players
            or team in overrides
        ):
            raise ValueError("Expected one confirmed five per team.")
        overrides[team] = players
    allrows = rows + q
    first, reverse, elo = map(np.asarray, zip(*(vectors[m.key] for m in allrows)))
    features = [[], []]
    tokens = [[], []]
    ranked, changed = [], []
    for i, m in enumerate(allrows):
        entry = [
            book.lookup(t, m.day, overrides if i >= len(rows) else {})
            for t in (m.first, m.second)
        ]
        ranked.append(all(entry))
        changed.append(all(entry) and any(v[3] for v in entry))
        for side in (0, 1):
            own, other = entry[side], entry[1 - side]
            if own and other:
                features[side].append(own[0] + other[0] + own[1] + other[1])
                tokens[side].append(
                    {
                        **{p: 1 for p in own[2] - other[2]},
                        **{p: -1 for p in other[2] - own[2]},
                    }
                )
            else:
                features[side].append([0.0] * 12)
                tokens[side].append({})
    return {
        "a": first,
        "b": reverse,
        "elo": elo,
        "y": np.array([m.won for m in allrows]),
        "days": np.array([m.day for m in allrows]),
        "bo3": np.array([m.best_of == 3 for m in allrows]),
        "observed": np.arange(len(allrows)) < len(rows),
        "ranked": np.array(ranked),
        "changed": np.array(changed),
        "features": np.asarray(features),
        "tokens": tokens,
        "pairs": pairs,
        "history": rows,
        "confirmed_history": known,
    }


def train(d, start, train_from=date.min):
    days, obs, y = d["days"], d["observed"], d["y"]
    fit = obs & (days >= train_from) & (days < start - timedelta(days=60))
    tune = (
        obs & (days >= start - timedelta(days=60)) & (days < start - timedelta(days=30))
    )
    cal = (
        obs & (days >= start - timedelta(days=30)) & (days < start - timedelta(days=1))
    )
    if not all(m.any() for m in (fit, tune, cal)):
        raise ValueError("Need historical series in the training, tuning and calibration periods")
    with threadpool_limits(limits=3):
        raw, _ = fit_models(d["a"], d["b"], y, fit, tune)
    raw["elo"] = d["elo"]
    base = calibrate_and_select(raw, y, cal)[0]["equal_weight_blend"]
    result = {"baseline": base}
    epochs = {}
    fit, tune, cal = (mask & d["ranked"] for mask in (fit, tune, cal))
    if any(mask.sum() < 60 or len(np.unique(y[mask])) < 2 for mask in (fit, tune, cal)):
        return {name: base.copy() for name in MODELS}, {
            "fallback": "Insufficient pre-stage ranked series"
        }
    dic = DictVectorizer()
    dic.fit([d["tokens"][0][i] for i in np.flatnonzero(fit)])
    players = [dic.transform(t) for t in d["tokens"]]
    for name, columns in (("rank_net", 4), ("roster_net", 12)):
        dense = [
            np.column_stack((x, d["features"][j, :, :columns]))
            for j, x in enumerate((d["a"], d["b"]))
        ]
        scaler = StandardScaler().fit(np.vstack([x[fit] for x in dense]))
        x = [csr_matrix(np.clip(scaler.transform(v), -8, 8)) for v in dense]
        if name == "roster_net":
            x = [hstack((v, players[j]), format="csr") for j, v in enumerate(x)]
        with threadpool_limits(limits=3):
            p, epochs[name] = neural(*x, y, fit, tune)
        slope = min(
            np.linspace(0.5, 1.5, 51),
            key=lambda s: log_loss(
                y[cal], scale_probabilities(p[cal], s), labels=[0, 1]
            ),
        )
        result[name] = np.where(
            d["ranked"], 0.5 * base + 0.5 * scale_probabilities(p, slope), base
        )
    # Previous VRS challenger and a calibration-only combination. The test period
    # never selects the mixture, including when predicting an upcoming stage.
    gap = (d["features"][0, :, 1] - d["features"][0, :, 3])[:, None]
    mask = cal & d["bo3"]
    if np.unique(y[mask]).size != 2:
        mask = cal
    rank_model = LogisticRegression(fit_intercept=False, C=1).fit(gap[mask], y[mask])
    result["prior_vrs"] = np.where(
        d["ranked"], 0.5 * base + 0.5 * rank_model.predict_proba(gap)[:, 1], base
    )
    mat = np.column_stack([result[k] for k in ("prior_vrs", "rank_net", "roster_net")])
    anchor = mixture_weights(mat[mask], y[mask], np.array([0.5, 0.25, 0.25]))
    result["adaptive_net"] = base.copy()
    epochs["weights"] = {}
    for flag in (False, True):
        group = d["ranked"] & (d["changed"] == flag)
        subset = mask & group
        weights = (
            mixture_weights(mat[subset], y[subset], anchor)
            if subset.sum() >= 40
            else anchor
        )
        epochs["weights"][str(flag)] = weights.tolist()
        result["adaptive_net"][group] = mat[group] @ weights
    return result, epochs
