"""Optimize an eight-team knockout bracket for a target number of result challenges."""

import argparse
import json
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np

from pickem.models.temporal_features import map_key, read_series


def brackets():
    """The first two quarter-finals feed one semi-final, the last two the other."""
    paths = []
    for choices in product((0, 1), repeat=7):
        field = list(range(8))
        games = []
        for choice in choices:
            first, second = field[:2]
            win, loss = (second, first) if choice else (first, second)
            games.append((win, loss))
            field = field[2:] + [win]
        paths.append(games)
    return np.array(paths)


PATHS = brackets()
CARDS = PATHS[:, :, 0]
FORM_SCALES = {"frozen": (0,), "adaptive": (0, .25, .45), "fixed": (.45,)}


def challenges(cards, outcomes):
    hits = cards[:, None, :] == outcomes[None, :, :]
    return np.stack((hits[:, :, :4].sum(axis=2) >= 2,
                     hits[:, :, 4:6].any(axis=2), hits[:, :, 6]), axis=2)


def map_logits(bo3):
    # Invert the probability of winning at least two of three exchangeable maps.
    low = np.zeros_like(bo3)
    high = np.ones_like(bo3)
    for _ in range(45):
        p = (low + high) / 2
        below = p * p * (3 - 2 * p) < bo3
        low = np.where(below, p, low)
        high = np.where(below, high, p)
    p = (low + high) / 2
    return np.log(p / (1 - p))


def posterior(base, design, wins, counts, scale, noise):
    """Sample shared team form and estimate its evidence from Swiss scores alone."""
    n = design.shape[1]
    if scale == 0 or not len(wins):
        score = (wins * base - counts * np.logaddexp(0, base)).sum()
        return np.zeros((1, n)), np.ones(1), score

    # Gaussian prior on log-odds offsets. Fit a Laplace proposal, then correct
    # its tails by importance weighting under the original map likelihood.
    precision = 1 / scale**2
    center = np.zeros(n)
    for _ in range(30):
        prob = 1 / (1 + np.exp(-(base + design @ center)))
        curvature = counts * prob * (1 - prob)
        hessian = precision * np.eye(n) + (design.T * curvature) @ design
        gradient = design.T @ (wins - counts * prob) - precision * center
        step = np.linalg.solve(hessian, gradient)
        center += step
        if np.max(np.abs(step)) < 1e-10:
            break
    factor = np.linalg.cholesky(hessian)
    offsets = center + np.linalg.solve(factor.T, noise.T).T
    eta = base + offsets @ design.T
    log_w = (wins * eta - counts * np.logaddexp(0, eta)).sum(axis=1)
    log_w += (np.square(noise).sum(axis=1) - precision * np.square(offsets).sum(axis=1)) / 2
    weights = np.exp(log_w - log_w.max())
    evidence = log_w.max() + np.log(weights.mean()) - n * np.log(scale) - np.log(factor.diagonal()).sum()
    return offsets, weights / weights.sum(), evidence


def path_mass(logits, offsets, weights, final_bo):
    """Integrate complete paths so that the same team form persists across rounds."""
    p = 1 / (1 + np.exp(-(logits + offsets[:, :, None] - offsets[:, None, :])))
    bo3 = p**2 * (3 - 2 * p)
    final = bo3 if final_bo == 3 else p**3 * (10 - 15 * p + 6 * p**2)
    return bracket_mass(bo3, final, weights)


def bracket_mass(bo3, final, weights):
    mass = np.empty(len(PATHS))
    for i, path in enumerate(PATHS):
        chance = weights.copy()
        for first, second in path[:6]:
            chance *= bo3[:, first, second]
        winner, loser = path[6]
        mass[i] = chance @ final[:, winner, loser]
    return mass


def distribution(data, form="frozen", draws=8192, seed=42, *, history=None, adjust=None):
    scales = FORM_SCALES[form]
    teams = data["seeds"]
    spec = data["playoffs"]
    quarters = spec["quarters"]
    final_bo = spec["final_bo"]
    if (len(quarters) != 4 or any(not isinstance(pair, list) or len(pair) != 2 for pair in quarters)
            or final_bo not in (3, 5)):
        raise ValueError("Supply four ordered quarter-final pairs and a BO3 or BO5 final")
    field = [name for pair in quarters for name in pair]
    if not all(isinstance(t, str) and t.strip() for t in teams + field):
        raise ValueError("Supply nonempty team names")
    index = {name: i for i, name in enumerate(teams)}
    if len(index) != len(teams) or len(set(field)) != 8 or not set(field) <= index.keys():
        raise ValueError("Supply distinct seeds and eight distinct qualified teams from those seeds")
    if draws < 2:
        raise ValueError("Use at least two samples")
    ids = [index[t] for t in field]
    scores = spec.get("swiss", [])
    if form != "frozen" and not scores:
        raise ValueError("Supply playoffs.swiss map scores to update form")
    n = len(teams)
    design = np.zeros((len(scores), n))
    wins = np.zeros(len(scores))
    counts = np.zeros(len(scores))
    seen = set()
    for i, (a, b, x, y) in enumerate(scores):
        pair = frozenset((a, b))
        if (len(pair) != 2 or not pair <= index.keys() or pair in seen or
                (x, y) not in ((1, 0), (2, 0), (2, 1))):
            raise ValueError(f"Invalid or duplicate Swiss result {a} vs {b}")
        seen.add(pair)
        design[i, index[a]], design[i, index[b]] = 1, -1
        wins[i], counts[i] = x, x + y

    noise = None
    if form != "frozen":
        rng = np.random.default_rng(seed)
        half = rng.standard_normal(((draws + 1) // 2, n))
        noise = np.vstack((half, -half))[:draws]
    masses, evidence = [], []
    if not data["models"]:
        raise ValueError("Supply at least one model")
    if adjust and (history is None or form != "frozen"):
        raise ValueError("Adjustments require history and frozen form")
    priors = []
    for model in data["models"]:
        bo3 = np.array(model["bo3"], dtype=float)
        weight = model["weight"]
        if not np.isfinite(weight) or weight <= 0 or bo3.shape != (n, n):
            raise ValueError("Expected a positive model weight and square BO3 matrix in seed order")
        np.fill_diagonal(bo3, .5)
        if not (np.all((bo3 >= 0) & (bo3 <= 1)) and
                np.allclose(bo3 + bo3.T, 1, rtol=0, atol=1e-9)):
            raise ValueError("BO3 probabilities must be complementary and in [0, 1]")
        logits = map_logits(bo3)
        if form == "frozen":
            priors.append(logits[np.ix_(ids, ids)])
            evidence.append(np.log(weight))
            continue
        base = np.array([logits[index[a], index[b]] for a, b, _, _ in scores])
        for scale in scales:
            offsets, weights, score = posterior(base, design, wins, counts, scale, noise)
            masses.append(path_mass(logits[np.ix_(ids, ids)], offsets[:, ids], weights, final_bo))
            evidence.append(np.log(weight) + score)
    relative = np.exp(evidence - np.max(evidence))
    if form == "frozen":
        weights = relative / relative.sum()
        if adjust:
            from pickem.playoffs.knockout import adjusted_matrices
            day = date.fromisoformat(data["date"])
            pool = tuple(map_key(m) for m in data.get("map_pool", []))
            short, long = adjusted_matrices(history, day, field, np.stack(priors), pool, adjust)
            mass = bracket_mass(short, short if final_bo == 3 else long, weights)
        else:
            mass = path_mass(np.stack(priors), np.zeros((len(priors), 8)), weights, final_bo)
        return field, mass, np.ones(1)
    mass = np.average(masses, axis=0, weights=relative)
    return field, mass, relative.reshape(-1, len(scales)).sum(axis=0) / relative.sum()


def recommend(field, mass, target=2, *, scenarios=None):
    if target not in (1, 2, 3):
        raise ValueError("Target must be 1, 2 or 3 result challenges")
    tasks = challenges(CARDS, CARDS)
    totals = tasks.sum(axis=2)
    success = (totals >= target) @ mass
    expected = totals @ mass
    order = [mass, expected.round(12), success.round(12)]
    if scenarios:
        # Limit how much the chosen card gives up to the optimum of each model.
        chances = (totals >= target) @ np.column_stack(list(scenarios.values()))
        regret = (chances.max(axis=0) - chances).max(axis=1)
        order.append(-regret.round(12))
    best = np.lexsort(order)[-1]
    picks = [field[i] for i in CARDS[best]]
    result = {
        "quarter_winners": picks[:4], "finalists": picks[4:6], "champion": picks[6],
        "target": target, "success_probability": float(success[best]),
        "task_probabilities": dict(zip(("quarters", "semis", "title"), (mass @ tasks[best]).tolist())),
        "tasks_distribution": np.bincount(totals[best], weights=mass, minlength=4).tolist(),
    }
    if scenarios:
        result["max_regret"] = float(regret[best])
        result["success_by_model"] = dict(zip(scenarios, chances[best].tolist()))
    return result


def robust_card(field, scenarios, target=2):
    average = np.mean(list(scenarios.values()), axis=0)
    return recommend(field, average, target, scenarios=scenarios)


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem playoffs", description=__doc__)
    cli.add_argument("forecast", type=Path)
    cli.add_argument("--target", type=int, choices=(1, 2, 3), default=2)
    cli.add_argument("--form", choices=FORM_SCALES, default="frozen")
    cli.add_argument("--history", type=Path, help="Dated JSONL history for an adjustment")
    cli.add_argument("--adjust", choices=("maps", "knockout", "combined", "robust"))
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--draws", type=int, default=8192)
    args = cli.parse_args(argv)
    data = json.loads(args.forecast.read_text(encoding="utf-8-sig"))
    history = None
    if bool(args.history) != bool(args.adjust):
        cli.error("Use --history and --adjust together")
    if args.adjust:
        from pickem.playoffs.knockout import KnockoutHistory
        if args.form != "frozen":
            cli.error("Use --form frozen when applying an adjustment")
        if not data.get("date"):
            cli.error("Specify the forecast cutoff date in the input")
        cutoff = date.fromisoformat(data["date"])
        history = KnockoutHistory()
        history.extend(m for m in read_series(args.history) if m.day < cutoff)
    if args.adjust == "robust":
        field, mass, weights = distribution(data)
        scenarios = {"baseline": mass}
        for mode in ("maps", "knockout", "combined"):
            scenarios[mode] = distribution(data, history=history, adjust=mode)[1]
        result = robust_card(field, scenarios, args.target)
    else:
        field, mass, weights = distribution(data, args.form, args.draws, args.seed,
                                            history=history, adjust=args.adjust)
        result = recommend(field, mass, args.target)
    result["form"] = args.form
    if args.adjust:
        result["adjustment"] = args.adjust
        result["historical_series"] = sum(map(len, history.results.values())) // 2
        if args.adjust in ("knockout", "combined", "robust"):
            result["knockout_fitted"] = history.fit(cutoff) is not None
    result["form_weights"] = dict(zip(FORM_SCALES[args.form], weights.tolist()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
