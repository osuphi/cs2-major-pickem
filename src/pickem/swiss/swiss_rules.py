"""Valve Swiss pairings and Pick'Em scoring."""

PAIRING_PRIORITY = tuple(
    tuple(tuple(int(seed) - 1 for seed in pair) for pair in row.split())
    for row in (
        "16 25 34", "16 24 35", "15 26 34", "15 24 36", "14 26 35",
        "14 25 36", "16 23 45", "15 23 46", "13 26 45", "13 25 46",
        "14 23 56", "13 24 56", "12 36 45", "12 35 46", "12 34 56",
    )
)


def choose_round_2_3_pairs(teams, match_history):
    # Try the lowest seed first, but backtrack if that strands a rematch.
    def match(remaining):
        if not remaining:
            return []
        first = remaining[0]
        for i in range(len(remaining) - 1, 0, -1):
            opponent = remaining[i]
            if opponent in match_history[first]:
                continue
            rest = match(remaining[1:i] + remaining[i + 1:])
            if rest is not None:
                return [(first, opponent), *rest]
        return None

    pairs = match(list(teams))
    if pairs is None:
        raise ValueError("Invalid round two or three group: no rematch-free pairing")
    return pairs


def choose_round_4_5_pairs(teams, match_history):
    if len(teams) != 6:
        raise ValueError("Round four and five Swiss groups need six teams")
    for priority in PAIRING_PRIORITY:
        pairs = [(teams[a], teams[b]) for a, b in priority]
        if all(b not in match_history[a] for a, b in pairs):
            return pairs
    return [(teams[a], teams[b]) for a, b in PAIRING_PRIORITY[0]]


def get_buchholz_sorted_groups(records, match_history, active_teams, team_seeds):
    def order(team):
        difficulty = sum(records[opponent][0] - records[opponent][1]
                         for opponent in match_history[team])
        return -difficulty, team_seeds[team]
    return sorted(active_teams, key=order)


def round_pairings(seeds, round_index, records, history, seed_index, all_bo3=False):
    if round_index == 0:
        return [(a, b, 3 if all_bo3 else 1) for a, b in zip(seeds[:8], seeds[8:])]
    groups = {}
    for team in seeds:
        w, l = records[team]
        if max(w, l) < 3:
            groups.setdefault((w, l), []).append(team)
    choose = choose_round_2_3_pairs if round_index < 3 else choose_round_4_5_pairs
    pairs = []
    for score, teams in groups.items():
        ordered = get_buchholz_sorted_groups(records, history, teams, seed_index)
        best_of = 3 if all_bo3 or 2 in score else 1
        pairs.extend((a, b, best_of) for a, b in choose(ordered, history))
    return pairs
