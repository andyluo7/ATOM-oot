"""Python entrypoint for running ATOM Mesh with a Python-owned engine.

This module intentionally mirrors the engine/tokenizer initialization used by
``atom.entrypoints.openai.api_server``. The Rust side receives the already
constructed Python objects and uses them in ``AtomStandaloneRouter``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

logger = logging.getLogger("atom")

engine: Any | None = None
tokenizer: Any | None = None
model_name: str | None = None


def import_mesh_python() -> Any:
    # Provided by the Rust PyO3 module in atom/mesh/src/python/mod.rs.
    import mesh_python

    return mesh_python


def print_version(verbose: bool = False) -> None:
    try:
        mesh_python = import_mesh_python()
        version_fn = (
            mesh_python.version_verbose_string
            if verbose
            else mesh_python.version_string
        )
        print(version_fn())
    except Exception:
        print("ATOM Mesh Python interface")


def initialize_engine(args: argparse.Namespace) -> tuple[Any, Any, str]:
    from atom.model_engine.arg_utils import EngineArgs
    from atom.model_engine.llm_engine import _load_tokenizer

    global engine, tokenizer, model_name

    logger.info("Loading tokenizer from %s...", args.model)
    tokenizer = _load_tokenizer(args.model, args.trust_remote_code)
    model_name = args.model

    logger.info("Initializing engine with model %s...", args.model)
    engine_args = EngineArgs.from_cli_args(args)
    engine = engine_args.create_engine(tokenizer=tokenizer)
    return engine, tokenizer, model_name


def parse_engine_args(raw_args: list[str]) -> tuple[argparse.Namespace, list[str]]:
    from atom.model_engine.arg_utils import EngineArgs

    parser = argparse.ArgumentParser(description="ATOM Mesh Python interface")
    EngineArgs.add_cli_args(parser)
    parser.add_argument(
        "--atom-standalone",
        "--atom_standalone",
        action="store_true",
        default=False,
    )
    return parser.parse_known_args(raw_args)


def remove_atom_standalone_args(raw_args: list[str]) -> list[str]:
    return [
        arg
        for arg in raw_args
        if arg not in ("--atom-standalone", "--atom_standalone")
    ]


def atom_standalone_requested(args: list[str]) -> bool:
    return "--atom-standalone" in args or "--atom_standalone" in args


def main() -> None:
    raw_args = sys.argv[1:]
    for arg in raw_args:
        if arg in ("--version", "-V"):
            print_version(verbose=False)
            return
        if arg == "--version-verbose":
            print_version(verbose=True)
            return
    
    # Determine if we should use the atom-standalone mode.
    use_atom_standalone = atom_standalone_requested(raw_args)
    # Import the mesh_python module.
    mesh_python = import_mesh_python()

    if use_atom_standalone:
        engine_args, mesh_args = parse_engine_args(raw_args)
        mesh_args = remove_atom_standalone_args(mesh_args)
        parsed_args = mesh_python.parse_from(mesh_args)
        cli_args = parsed_args["cli_args"]
        py_engine, py_tokenizer, py_model_name = initialize_engine(engine_args)

        print("\033[32mATOM starting...\033[0m")
        print(f"\033[32mHost: {cli_args['host']}:{cli_args['port']}\033[0m")
        mesh_python.launch_mesh(
            server_config=parsed_args["server_config"],
            engine=py_engine,
            tokenizer=py_tokenizer,
            model_name=py_model_name,
        )
    else:
        parsed_args = mesh_python.parse_from(raw_args)
        cli_args = parsed_args["cli_args"]
        prefill_urls = parsed_args["prefill_urls"]

        print("\033[32mAtomesh starting...\033[0m")
        print(f"\033[32mHost: {cli_args['host']}:{cli_args['port']}\033[0m")
        mode = (
            "PD Disaggregated"
            if cli_args["pd_disaggregation"]
            else f"Regular ({cli_args['backend']})"
        )
        print(f"Mode: {mode}")
        print(f"Policy: {cli_args['policy']}")

        if cli_args["pd_disaggregation"] and prefill_urls:
            print(f"Prefill nodes: {prefill_urls}")
            print(f"Decode nodes: {cli_args['decode']}")

        mesh_python.launch_mesh(
            server_config=parsed_args["server_config"],
            engine=None,
            tokenizer=None,
            model_name=None,
        )


if __name__ == "__main__":
    main()
