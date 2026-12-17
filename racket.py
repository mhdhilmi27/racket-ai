#!/usr/bin/env python3
"""Practical RacketAI launcher. Run without arguments for the interactive menu."""

import argparse
import json
import os
from pathlib import Path
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "federated_learning/training/results"
SCRIPTS = {
    "collect": "data_collector/collect_data.py",
    "export": "federated_learning/training/export_data.py",
    "train": "federated_learning/training/train_arduino.py",
    "fl-coordinator": "federated_learning/training/fl_BLE_PC.py",
    "fl-client": "federated_learning/training/train_arduino_fl.py",
    "evaluate": "federated_learning/inference/run_inference.py",
    "upload": "federated_learning/inference/load_trained_model.py",
    "live": "federated_learning/inference/live_inference.py",
    "erase": "Verifying/TestArduino/delete_save_model.py",
}


def name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("Use a name with letters, digits, _, - or .")
    return value


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Must be zero or greater")
    return number


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    def operation(command, description, port=False):
        p = sub.add_parser(command, help=description, description=description)
        p.add_argument("--dry-run", action="store_true", help="Print commands without running them or changing files")
        if port:
            p.add_argument("--port", help="Serial port (otherwise auto-detect one Arduino)")
        return p

    p = operation("collect", "Record labeled CSVs using the collector firmware", True)
    p.add_argument("--player", type=name, required=True)
    p = operation("export", "Export datasets and initial weights; no reference training")
    p.add_argument("--players", nargs="+", type=name, required=True)
    p.add_argument("--mode", choices=("single", "federated"), required=True)
    p = operation("train", "Train one Arduino over USB", True)
    p.add_argument("--players", nargs="+", type=name, required=True)
    p.add_argument("--epochs", type=positive, default=50)
    p.add_argument("--run-id", type=name)
    p = operation("fl-coordinator", "Start the PC BLE coordinator")
    p.add_argument("--devices", type=positive, required=True)
    p.add_argument("--epochs", type=positive, default=50)
    p.add_argument("--run-id", type=name, required=True)
    p.add_argument("--save", type=Path, help="Optional additional .npy export")
    p = operation("fl-client", "Start one board's USB training process", True)
    dataset = p.add_mutually_exclusive_group(required=True)
    dataset.add_argument("--player", type=name)
    dataset.add_argument("--data-dir", type=Path)
    p.add_argument("--client-id", type=nonnegative, required=True)
    p.add_argument("--epochs", type=positive, default=50)
    p.add_argument("--run-id", type=name, required=True)
    p.add_argument("--num-clients", type=positive, default=1, help="Optional dataset shard count, not board count")
    p.add_argument("--seed", type=nonnegative, default=42)
    p.add_argument("--quiet", action="store_true")
    p = operation("fl", "Start coordinator and all board trainers together")
    p.add_argument("--client", nargs=2, action="append", required=True, metavar=("PLAYER", "PORT"))
    p.add_argument("--epochs", type=positive, default=50)
    p.add_argument("--run-id", type=name, required=True)
    p.add_argument("--quiet", action="store_true", help="Suppress per-batch trainer output")
    p = operation("evaluate", "Evaluate a model on a player's held-out test data", True)
    p.add_argument("--run-id", type=name, required=True)
    p.add_argument("--model", type=name, default="client_0")
    p.add_argument("--norm-from", type=name)
    p.add_argument("--player", type=name, required=True)
    p.add_argument("--no-save", action="store_true")
    p = operation("upload", "Upload, verify and save a model to Arduino flash", True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", type=name)
    source.add_argument("--model-dir", type=Path)
    p.add_argument("--model", type=name, default="client_0")
    p.add_argument("--norm-from", type=name)
    p.add_argument("--weights-file")
    p.add_argument("--norm-dir", type=Path)
    operation("live", "Display only readable Stroke: predictions", True)
    operation("erase", "Delete the flash model (requires typing DELETE)", True)
    p = sub.add_parser("results", help="List saved training runs and evaluation results")
    p.add_argument("--run-id", type=name)
    sub.add_parser("ports", help="List serial ports")
    p = sub.add_parser("guide", help="Print hardware setup or continual learning instructions")
    p.add_argument("topic", choices=("setup", "continual"), default="setup", nargs="?")
    return parser


def command_for(action, arguments):
    return [sys.executable, "-u", str(ROOT / SCRIPTS[action]), *arguments]


def build_commands(args):
    """Return labeled subprocess commands without starting hardware or writing files."""
    if args.command == "fl":
        players = [name(player) for player, _ in args.client]
        ports = [port for _, port in args.client]
        if len(set(players)) != len(players):
            raise ValueError("Choose a different player for each board")
        if any(not port.strip() for port in ports) or len(set(ports)) != len(ports):
            raise ValueError("Choose a different, nonempty serial port for each board")
        shared = ["--epochs", str(args.epochs), "--run-id", args.run_id]
        commands = [("coordinator", command_for("fl-coordinator", ["--devices", str(len(players)), *shared]))]
        for index, (player, port) in enumerate(args.client):
            flags = ["--player", player, "--port", port, "--client-id", str(index), *shared]
            if args.quiet:
                flags.append("--quiet")
            commands.append((f"client_{index}:{player}", command_for("fl-client", flags)))
        return commands

    if args.command == "upload":
        if args.norm_from and not args.run_id:
            raise ValueError("--norm-from requires --run-id")
        if args.run_id and (args.weights_file or args.norm_dir):
            raise ValueError("--weights-file/--norm-dir require --model-dir")
        if args.model != "client_0" and not args.run_id:
            raise ValueError("--model requires --run-id")
    if hasattr(args, "players") and len(set(args.players)) != len(args.players):
        raise ValueError("Player names must be unique")
    if args.command == "fl-client" and args.num_clients > 1 and args.client_id >= args.num_clients:
        raise ValueError("When sharding, --client-id must be less than --num-clients")

    flags = []
    for key, value in vars(args).items():
        if key in ("command", "dry_run") or value is None or value is False:
            continue
        flags.append("--" + key.replace("_", "-"))
        if value is True:
            continue
        if isinstance(value, Path):
            # Child cwd is always ROOT; preserve the caller's relative path meaning.
            flags.append(str(value.resolve()))
        elif isinstance(value, list):
            flags.extend(map(str, value))
        else:
            flags.append(str(value))
    if args.command == "export":
        flags.append("--export-only")
    return [(args.command, command_for(args.command, flags))]


def preflight_fl(args):
    """Validate every dataset before any process starts; use the actual trainer loaders."""
    import numpy as np
    from federated_learning.shared.run_paths import resolve_data_dir
    from federated_learning.training.train_arduino_fl import load_dataset, load_initialization

    if (RESULTS / args.run_id).exists():
        raise ValueError("Run already exists. Use a new --run-id; complete runs never reuse output folders.")
    reference = None
    for player, _ in args.client:
        data_dir = resolve_data_dir(player=player)
        try:
            for split in ("train", "val", "test"):
                _, labels = load_dataset(data_dir, split)
                if len(labels) == 0:
                    raise ValueError(f"Empty {split} split for {player}")
            initialization = load_initialization(data_dir)
        except AssertionError as error:
            raise ValueError(f"Invalid dataset or initialization for {player}; re-export this dataset.") from error
        if reference is not None and not all(np.array_equal(a, b) for a, b in zip(reference, initialization)):
            raise ValueError("FL clients need identical initial weights and normalization. "
                             "Export all participating players together with --mode federated.")
        reference = initialization


def process_options():
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def stop_processes(processes):
    alive = [p for p in processes if p.poll() is None]
    for process in alive:
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    for process in alive:
        try:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.terminate()
    for process in alive:
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_one(command):
    process = subprocess.Popen(command, cwd=ROOT, **process_options())
    try:
        return process.wait()
    finally:
        stop_processes([process])


def run_group(commands):
    """Supervise all FL processes, draining output continuously to avoid pipe deadlocks."""
    processes = []
    readers = []
    output = queue.Queue()

    def read_output(label, process):
        try:
            for line in process.stdout:
                output.put((label, line.rstrip("\n")))
        finally:
            process.stdout.close()

    def drain():
        while True:
            try:
                label, line = output.get_nowait()
            except queue.Empty:
                break
            print(f"[{label}] {line}", flush=True)

    try:
        for label, command in commands:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, errors="replace",
                                       **process_options())
            processes.append(process)
            reader = threading.Thread(target=read_output, args=(label, process), daemon=True)
            reader.start()
            readers.append(reader)
        while True:
            drain()
            statuses = [p.poll() for p in processes]
            if any(code is not None and code != 0 for code in statuses):
                print("A federated process failed; stopping the other processes.", file=sys.stderr)
                return 1
            if all(code is not None for code in statuses):
                return 0
            time.sleep(0.05)
    finally:
        stop_processes(processes)
        for reader in readers:
            reader.join(timeout=2)
        drain()


def show_results(run_id=None):
    def read_summary(path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    print(f"Training results: {RESULTS}")
    runs = [RESULTS / run_id] if run_id else sorted(RESULTS.glob("*"))
    if run_id and not runs[0].is_dir():
        raise ValueError(f"Run not found: {run_id}")
    found = False
    for run in runs:
        if not run.is_dir():
            continue
        found = True
        print(f"\n{run.name}")
        for participant in sorted(p for p in run.iterdir() if p.is_dir()):
            meta = read_summary(participant / "metadata.json")
            weights = next((f for f in ("global_weights.bin", "arduino_trained_weights.bin", "trained_model/weights.bin")
                            if (participant / f).is_file()), "no final weights")
            print(f"  {participant.name}: {meta.get('status', 'unknown status')} | {weights}")
    if not found:
        print("  No training runs found.")
    inference = ROOT / "federated_learning/inference/results"
    print(f"\nEvaluation results: {inference}")
    for summary in sorted(inference.glob("*/summary.json")):
        data = read_summary(summary)
        if run_id and data.get("run_id") != run_id:
            continue
        accuracy = data.get("accuracy")
        score = f"{accuracy:.1%}" if isinstance(accuracy, (int, float)) else "unknown accuracy"
        print(f"  {summary.parent.name}: {score}")
    print(f"\nReport results: {ROOT / 'federated_learning/finalresults'}")
    print(f"Recording visualization: {ROOT / 'Verifying/notebooks/IMU_data_visualization.ipynb'}")


def execute(args):
    if args.command == "guide":
        documentation = (ROOT / "docs/documentation.md").read_text(encoding="utf-8")
        start = f"<!-- guide:{args.topic}:start -->"
        end = f"<!-- guide:{args.topic}:end -->"
        if documentation.count(start) != 1 or documentation.count(end) != 1:
            raise ValueError(f"Guide section missing or ambiguous: {args.topic}")
        section = documentation.split(start, 1)[1].split(end, 1)[0].strip()
        # HTML anchors support GitHub navigation but add noise in the terminal.
        print(re.sub(r'^<a id="[^"]+"></a>\n', '', section))
        return 0
    if args.command == "ports":
        from serial.tools import list_ports
        ports = list(list_ports.comports())
        for port in ports:
            print(f"{port.device}: {port.description}")
        if not ports:
            print("No serial ports detected.")
        return 0
    if args.command == "results":
        show_results(args.run_id)
        return 0

    commands = build_commands(args)
    if args.dry_run:
        for label, command in commands:
            rendered = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
            print(f"{label}: {rendered}")
        return 0
    if args.command == "fl":
        preflight_fl(args)
        print("Keep only the participating RacketFL boards powered; use unique BLE names.", flush=True)
        print("Ctrl+C stops the coordinator and every trainer. Reset boards after an interrupted FL run.", flush=True)
        return run_group(commands)
    return run_one(commands[0][1])


def ask(label, default=None):
    value = input(label + (f" [{default}]" if default is not None else "") + ": ").strip()
    if value:
        return value
    if default is not None:
        return str(default)
    raise ValueError(f"{label} is required")


def ask_port(argv):
    port = ask("Serial port (blank = auto-detect)", "")
    if port:
        argv.extend(["--port", port])


def menu_arguments(choice):
    if choice == "1":
        argv = ["collect", "--player", ask("Player")]
        ask_port(argv)
        return argv
    if choice == "2":
        return ["export", "--mode", ask("Mode: single or federated", "federated"),
                "--players", *ask("Players separated by spaces").split()]
    if choice == "3":
        argv = ["train", "--players", *ask("Players separated by spaces").split(),
                "--epochs", ask("Epochs", "50")]
        run = ask("New run ID (blank = automatic)", "")
        if run:
            argv += ["--run-id", run]
        ask_port(argv)
        return argv
    if choice == "4":
        kind = ask("1 = complete run, 2 = PC BLE coordinator, 3 = one Arduino trainer", "1")
        action = {"1": "fl", "2": "fl-coordinator", "3": "fl-client"}.get(kind)
        if not action:
            raise ValueError("Choose 1, 2 or 3")
        argv = [action, "--run-id", ask("Run ID (same for every process)"), "--epochs", ask("Epochs", "50")]
        if kind == "1":
            for index in range(positive(ask("Number of boards", "3"))):
                argv += ["--client", ask(f"Client {index} player"), ask(f"Client {index} serial port")]
        elif kind == "2":
            argv += ["--devices", ask("Number of boards", "3")]
        else:
            argv += ["--client-id", ask("Client ID", "0"), "--player", ask("Player")]
            ask_port(argv)
        return argv
    if choice in ("5", "6"):
        argv = ["evaluate" if choice == "5" else "upload"]
        if choice == "6" and ask("Source: run or folder", "run") == "folder":
            argv += ["--model-dir", ask("Model folder"), "--weights-file", ask("Weights filename", "global_weights.bin")]
            norm = ask("Normalization folder (blank = model folder)", "")
            if norm:
                argv += ["--norm-dir", norm]
        else:
            argv += ["--run-id", ask("Run ID"), "--model", ask("Model: client_N, coordinator or on_device", "client_0")]
            norm = ask("Normalization participant (coordinator needs client_N; otherwise blank)", "")
            if norm:
                argv += ["--norm-from", norm]
        if choice == "5":
            argv += ["--player", ask("Test player")]
        ask_port(argv)
        return argv
    if choice in ("7", "9"):
        argv = ["live" if choice == "7" else "erase"]
        ask_port(argv)
        return argv
    return {"8": ["guide", "continual"], "10": ["results"],
            "11": ["guide", "setup"], "12": ["ports"]}.get(choice)


def interactive(parser):
    while True:
        print("\nRacketAI\n"
              "1. Collect recordings to PC\n2. Prepare datasets\n3. Train one Arduino\n"
              "4. Federated learning (PC BLE + Arduino trainers)\n5. Evaluate a saved model\n"
              "6. Upload / restore a model\n7. Display live predictions\n"
              "8. Continual learning instructions\n9. Delete saved Arduino model\n"
              "10. View runs and results\n11. Hardware setup instructions\n12. List serial ports\n0. Exit")
        try:
            choice = input("Choose: ").strip()
            if choice == "0":
                return 0
            argv = menu_arguments(choice)
            if argv is None:
                print("Choose a listed option.")
                continue
            code = execute(parser.parse_args(argv))
            if code:
                print(f"Command failed (exit code {code}). See the output above.")
        except EOFError:
            return 0
        except KeyboardInterrupt:
            print("\nStopped. Returning to menu.")
        except SystemExit as error:
            if error.code not in (0, 2):
                raise
        except (ValueError, argparse.ArgumentTypeError, OSError, ImportError) as error:
            print(f"Error: {error}", file=sys.stderr)


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        return interactive(parser) if args.command is None else execute(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except (ValueError, argparse.ArgumentTypeError, OSError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
