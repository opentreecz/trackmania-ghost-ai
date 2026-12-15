"""CLI entry points for Trackmania Ghost AI.

Provides the console scripts defined in ``pyproject.toml``:
    tm-train, tm-worker, tm-server, tm-evaluate
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from trackmania_ghost_ai.config import load_config, sync_tmrl_config
from trackmania_ghost_ai.gamepad import check_virtual_gamepad


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="Path to YAML config file (default: configs/training.yaml)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def _require_virtual_gamepad() -> None:
    """Exit with a clear error, before anything starts, if TMRL can't drive the car."""
    try:
        check_virtual_gamepad()
    except RuntimeError as exc:
        logging.getLogger(__name__).error(
            "%s Run scripts\\windows\\check_env.cmd for details.", exc
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# tm-train
# ---------------------------------------------------------------------------


def _build_train_parser() -> argparse.ArgumentParser:
    parser = _base_parser("Train the Trackmania Ghost AI agent")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--local",
        dest="local",
        action="store_true",
        default=None,
        help="Run server, worker, and trainer in one process",
    )
    mode_group.add_argument(
        "--trainer-only",
        "--no-local",
        dest="local",
        action="store_false",
        help="Run only the trainer and connect to an external tm-server",
    )
    return parser


def train() -> None:
    """Run the training pipeline (all-in-one local mode or trainer-only)."""
    parser = _build_train_parser()
    args = parser.parse_args()
    _setup_logging(args.verbose)

    cfg = load_config(args.config)
    sync_tmrl_config(cfg)
    use_local = cfg.networking.local_mode if args.local is None else args.local

    if use_local:
        _require_virtual_gamepad()

        from trackmania_ghost_ai.pipeline import run_local

        run_local(cfg)
    else:
        from trackmania_ghost_ai.pipeline import build_trainer
        from trackmania_ghost_ai.training import run_trainer

        trainer = build_trainer(cfg)
        logging.getLogger(__name__).info(
            "Trainer connecting to %s:%d ...",
            cfg.networking.server_ip,
            cfg.networking.server_port,
        )
        run_trainer(trainer)


# ---------------------------------------------------------------------------
# tm-server
# ---------------------------------------------------------------------------


def server() -> None:
    """Run the tmrl relay server only."""
    parser = _base_parser("Run the tmrl relay server")
    args = parser.parse_args()
    _setup_logging(args.verbose)

    cfg = load_config(args.config)

    from trackmania_ghost_ai.pipeline import build_server

    srv = build_server(cfg)
    logging.getLogger(__name__).info(
        "Server listening on port %d (%s) ...",
        cfg.networking.server_port,
        type(srv).__name__,
    )
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Server stopped.")


# ---------------------------------------------------------------------------
# tm-worker
# ---------------------------------------------------------------------------


def worker() -> None:
    """Run a rollout worker (data collector)."""
    parser = _base_parser("Run a rollout worker")
    parser.add_argument(
        "--test-interval",
        type=int,
        default=10,
        help="Run a test episode every N training episodes",
    )
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument(
        "--record-demo",
        action="store_true",
        help="Drive yourself: record your laps to TmrlData/demos for training "
        "(the AI does not drive and no server is needed)",
    )
    recording.add_argument("--assist", action="store_true",
                           help="Hold F8 to take over from the AI (Windows)")
    args = parser.parse_args()
    _setup_logging(args.verbose)

    cfg = load_config(args.config)
    sync_tmrl_config(cfg)
    _require_virtual_gamepad()

    if args.record_demo or args.assist:
        if args.assist and sys.platform != "win32":
            parser.error("--assist requires Windows")
        from trackmania_ghost_ai.pipeline import record_demos

        record_demos(cfg, assisted=args.assist)
        return

    from trackmania_ghost_ai.pipeline import build_worker

    wkr = build_worker(cfg)
    logging.getLogger(__name__).info("Worker connecting to %s:%d ...",
                                     cfg.networking.server_ip, cfg.networking.server_port)
    wkr.run(test_episode_interval=args.test_interval)


# ---------------------------------------------------------------------------
# tm-evaluate
# ---------------------------------------------------------------------------


def evaluate() -> None:
    """Evaluate a trained model (test episodes only, no training)."""
    parser = _base_parser("Evaluate a trained Trackmania Ghost AI agent")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Weights to drive with: 'best' (the driver of the fastest lap so far), a .tmod "
        "path, or a file name in TmrlData/weights "
        "(default: latest trainer weights, falling back to worker weights)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of test episodes to run",
    )
    args = parser.parse_args()
    _setup_logging(args.verbose)

    cfg = load_config(args.config)
    sync_tmrl_config(cfg)
    _require_virtual_gamepad()

    from trackmania_ghost_ai.pipeline import run_evaluation

    try:
        run_evaluation(cfg, args.weights, args.episodes)
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Evaluation stopped.")
