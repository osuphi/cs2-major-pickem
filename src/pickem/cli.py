"""Run one Pick’Em command without importing the training stack at startup."""

import argparse
import sys
from importlib import import_module


COMMANDS = {
    "train": ("pickem.models.train", "Train pre-stage matchup models"),
    "optimize": ("pickem.optimization.optimize", "Select a Swiss card"),
    "placements": ("pickem.optimization.placements", "Compare undefeated placements"),
    "unbeaten": ("pickem.swiss.unbeaten", "Calculate undefeated pair probabilities"),
    "swiss-forecast": ("pickem.swiss.swiss_forecast", "Apply Swiss map and form adjustments"),
    "exact-swiss": ("pickem.swiss.exact_swiss", "Score a Swiss stage in progress"),
    "playoffs": ("pickem.playoffs.bracket", "Choose a knockout bracket"),
    "prospective": ("pickem.evaluation.prospective", "Freeze or score a pre-lock prediction"),
    "swiss-replay": ("pickem.evaluation.swiss_replay", "Replay a completed Swiss stage"),
    "card-stability": ("pickem.evaluation.card_stability", "Check the stability of a recommendation"),
    "decision-audit": ("pickem.evaluation.decision_audit", "Measure sensitivity to opening matches"),
    "evidence": ("pickem_experiments.evidence", "Study map history and opening prices"),
    "external-signals": ("pickem_experiments.external_signals", "Compare public forecasts"),
    "opening": ("pickem_experiments.opening", "Test an opening-round correction"),
    "playstyle": ("pickem_experiments.playstyle", "Study tactical matchups"),
    "stage-records": ("pickem_experiments.stage_records", "Compare stage record distributions"),
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="pickem",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="CS2 Major Pick’Em. Use pickem COMMAND --help for options.",
        epilog="\n".join(f"  {name:<20} {text}" for name, (_, text) in COMMANDS.items()),
    )
    parser.add_argument("command", metavar="COMMAND", choices=COMMANDS, help="choose one of the commands below")
    command = parser.parse_args(args[:1]).command
    try:
        module = import_module(COMMANDS[command][0])
    except ModuleNotFoundError as exc:
        if exc.name not in {"scipy", "sklearn", "threadpoolctl", "xgboost"}:
            raise
        parser.error(f"{command} requires additional dependencies. "
                     'From the repository, run python -m pip install ".[full]".')
    return module.main(args[1:])
