"""Find pre-stage tickets with high probability of five hits on independent draws."""

import argparse
import json
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np

from pickem.swiss.exact_swiss import sample_outcomes
from pickem.optimization.local_search import bitplanes, improve


def pass_count(ticket, planes):
    # levels[k] marks draws with at least k+1 correct picks so far.
    levels = [0] * 5
    for mask, plane in zip(ticket, planes):
        for i, hits in enumerate(plane):
            if mask & (1 << i):
                for k in range(4, 0, -1):
                    levels[k] |= levels[k - 1] & hits
                levels[0] |= hits
    return levels[4].bit_count()


def reassign(candidates):
    """Try every placement of the two undefeated teams among the eight qualifiers."""
    choices = set()
    for unbeaten, advancing, out in candidates:
        field = unbeaten | advancing
        for a, b in combinations([1 << i for i in range(16) if field & (1 << i)], 2):
            choices.add((a | b, field ^ (a | b), out))
    return choices


def rank_roles(ticket, selections):
    """Minimize the largest loss against each model's preferred 3-0 allocation."""
    options = sorted(reassign([ticket]))
    scores = np.array([[pass_count(t, planes) for planes in selections] for t in options])
    regret = (scores.max(axis=0) - scores).max(axis=1)
    order = sorted(range(len(options)), key=lambda i: (regret[i], -scores[i, 0], options[i] != ticket, options[i]))
    return [(options[i], int(regret[i]), scores[i].tolist()) for i in order]


def local_candidates(planes, stream):
    rng = np.random.default_rng(stream.spawn(1)[0])
    initial = improve(planes)
    candidates = set()
    for start in [initial] + [rng.permutation(initial) for _ in range(16)]:
        roles = improve(planes, start)
        candidates.add(tuple(sum(1 << i for i in range(16) if roles[i] == role) for role in (1, 2, 3)))
    return candidates


def neighbors(ticket):
    """All legal two-team exchanges, including teams left off the card."""
    for a, b in combinations((1 << i for i in range(16)), 2):
        if any(bool(mask & a) != bool(mask & b) for mask in ticket):
            yield tuple(mask ^ (a | b) if bool(mask & a) != bool(mask & b) else mask
                        for mask in ticket)


def rank_cards(tickets, counts):
    """Compare full cards in the same candidate pool, with the same draws per model."""
    best = counts.max(axis=0)
    regret = (best - counts).max(axis=1)
    total = counts.sum(axis=1)
    floor = counts.min(axis=1)
    costs = {"regret": regret, "mean": -total, "floor": -floor, "primary": -counts[:, 0]}
    rankings = {name: sorted(range(len(tickets)),
                             key=lambda i: (cost[i], -total[i], -floor[i], tickets[i]))
                for name, cost in costs.items()}
    return rankings, regret


def joint_search(forecasts, count, seed, top, criterion="regret"):
    """Search all slots. Do not use the final simulation stream for any selection."""
    if len(forecasts) < 2 or criterion not in ("regret", "mean", "floor"):
        raise ValueError("Supply at least two forecasts and a valid joint criterion")
    if count < 100 or not 1 <= top <= 2048:
        raise ValueError("Use at least 100 draws per split and 1 to 2048 finalists")
    base = forecasts[0]
    for d in forecasts:
        if (d.get("completed") or d["seeds"] != base["seeds"] or d.get("date") != base.get("date")
                or d.get("all_bo3", False) != base.get("all_bo3", False)):
            raise ValueError("Joint forecasts must use the same pre-stage date, seeds and format")

    candidates = set()
    selections = []
    # Reuse random numbers across forecasts, never across the three splits.
    for d in forecasts:
        discovery, selection, _ = np.random.SeedSequence(seed).spawn(3)
        draws = sample_outcomes(d, count, discovery)
        planes = bitplanes(draws)
        pool = local_candidates(planes, discovery)
        leader = min(pool, key=lambda t: (-pass_count(t, planes), t))
        candidates.update(pool)
        candidates.update(neighbors(leader))
        candidates.update(reassign([leader]))
        selections.append(bitplanes(sample_outcomes(d, count, selection)))
    tickets = sorted(candidates)
    counts = np.array([[pass_count(t, p) for p in selections] for t in tickets])
    rankings, regret = rank_cards(tickets, counts)
    selected = rankings[criterion][:top]
    leaders = {k: order[0] for k, order in rankings.items()}

    test = np.random.SeedSequence(seed).spawn(3)[2]
    tests = [bitplanes(sample_outcomes(d, count, test)) for d in forecasts]

    def report(i):
        ticket = tickets[i]
        card = {slot: [team for j, team in enumerate(base["seeds"]) if mask & (1 << j)]
                for slot, mask in zip(("3-0", "advances", "0-3"), ticket)}
        rates = [pass_count(ticket, p) / count for p in tests]
        return dict(card=card, selection_rate=float(counts[i, 0] / count),
                    max_regret=float(regret[i] / count), selection_by_model=(counts[i] / count).tolist(),
                    held_out_pass_rate=rates[0], held_out_by_model=rates,
                    held_out_mean=sum(rates) / len(rates), held_out_floor=min(rates))

    return dict(method="joint_" + criterion, search_draws=count, selection_draws=count,
                test_draws=count, model_count=len(forecasts), shortlisted=len(tickets),
                finalists=[report(i) for i in selected],
                comparison={k: report(i) for k, i in leaders.items()})


def search(data, executable, count, seed, top, *, recheck=False, role_models=(), precise_roles=False,
           joint_models=(), criterion="regret"):
    if joint_models:
        if executable or recheck or role_models or precise_roles:
            raise ValueError("Joint search uses its own candidate pool and cannot combine with other searches")
        return joint_search([data, *joint_models], count, seed, top, criterion)
    if criterion != "regret":
        raise ValueError("The joint criterion requires --joint-model")
    if precise_roles and role_models:
        raise ValueError("Choose either precise or multi-model 3-0 allocation")
    if precise_roles and "record_target" in data:
        raise ValueError("Exact undefeated allocation is incompatible with record reweighting")
    if data.get("completed"):
        raise ValueError("Ticket selection is for pre-stage use")
    for alternative in role_models:
        if (alternative.get("completed") or alternative["seeds"] != data["seeds"] or
                alternative.get("date") != data.get("date") or
                alternative.get("all_bo3", False) != data.get("all_bo3", False)):
            raise ValueError("Role models must use the same pre-stage date, seeds and format")
    if count < 100 or not 1 <= top <= 2048:
        raise ValueError("Use at least 100 draws per evaluation split and 1 to 2048 finalists")
    streams = np.random.SeedSequence(seed).spawn(3)
    draws = sample_outcomes(data, 16384 if executable else count, streams[0])
    if executable:
        executable = executable.absolute()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            draws.tofile(directory / "search.bin")
            subprocess.run([str(executable)], cwd=directory, check=True, stdout=subprocess.DEVNULL)
            rows = np.loadtxt(directory / "shortlist.txt", dtype=int, ndmin=2)
        candidates = [tuple(map(int, row[1:])) for row in rows]
        method = "exhaustive_sample_search"
    else:
        candidates = local_candidates(bitplanes(draws), streams[0])
        method = "multi_start_local_search"
    if recheck:
        candidates = reassign(candidates)
        method += "_recheck"
    selection = bitplanes(sample_outcomes(data, count, streams[1]))
    ranked = sorted(candidates, key=lambda t: (-pass_count(t, selection), t))
    details = {}
    if role_models:
        selections = [selection] + [bitplanes(sample_outcomes(alt, count, streams[1])) for alt in role_models]
        placements = rank_roles(ranked[0], selections)
        ranked = [t for t, _, _ in placements]
        details = {t: dict(max_regret=loss / count, selection_by_model=[p / count for p in values])
                   for t, loss, values in placements}
        method += "_robust_roles"
    test = bitplanes(sample_outcomes(data, count, streams[2]))
    finalists = []
    for ticket in ranked[:top]:
        card = {slot: [name for i, name in enumerate(data["seeds"]) if mask & (1 << i)]
                for slot, mask in zip(("3-0", "advances", "0-3"), ticket)}
        finalists.append({"card": card, "selection_rate": pass_count(ticket, selection) / count,
                          "held_out_pass_rate": pass_count(ticket, test) / count, **details.get(ticket, {})})
    extra = {}
    if precise_roles:
        from pickem.optimization.placements import compare
        initial = finalists[0]["card"]
        options = compare(data, initial, count, seed)
        extra = {"initial_card": initial, "role_options": len(options),
                 "role_selection_draws": count, "role_test_draws": count}
        finalists = [dict(row, selection_rate=row["raw_rate"]) for row in options[:top]]
        method += "_precise_roles"
    return {"method": method, "search_draws": len(draws), "selection_draws": count, **extra,
            "test_draws": count, "shortlisted": len(candidates), "finalists": finalists}


def main(argv=None):
    cli = argparse.ArgumentParser(prog="pickem optimize", description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--search-exe", type=Path, help="Compiled shortlist.cpp for all 10,090,080 legal cards")
    cli.add_argument("--draws", type=int, default=20000, help="Size of each selection and test split")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--top", type=int, default=5)
    cli.add_argument("--recheck", action="store_true", help="Recheck all 28 undefeated placements per shortlist field")
    cli.add_argument("--precise-roles", action="store_true",
                     help="Refine the first ticket using the exact joint distribution of the 3-0 pair")
    cli.add_argument("--role-model", type=Path, action="append", default=[],
                     help="Compare placements on an additional pre-stage forecast. Repeat for more models.")
    cli.add_argument("--joint-model", type=Path, action="append", default=[],
                     help="Compare complete cards across forecasts. Repeat for more forecasts.")
    cli.add_argument("--criterion", choices=("regret", "mean", "floor"), default="regret")
    args = cli.parse_args(argv)
    result = search(json.loads(args.input.read_text(encoding="utf-8-sig")), args.search_exe,
                    args.draws, args.seed, args.top, recheck=args.recheck, precise_roles=args.precise_roles,
                    role_models=[json.loads(p.read_text(encoding="utf-8-sig")) for p in args.role_model],
                    joint_models=[json.loads(p.read_text(encoding="utf-8-sig")) for p in args.joint_model],
                    criterion=args.criterion)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
