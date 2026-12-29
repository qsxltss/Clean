import argparse
import os
from pathlib import Path
import subprocess
import sys

from config import RECOVER, RESULTS, ROOT, ExperimentPaths


HERE = Path(__file__).resolve().parent
ORDER = ("victims", "recover-data", "baselines", "mobf", "attacks", "evaluate", "tables")
STAGES = (*ORDER, "train-victims", "all")


def validate_gpus(value):
    ids = value.split(",")
    if (len(ids) not in (2, 4, 6, 8) or len(set(ids)) != len(ids)
            or any(not item.isdecimal() or str(int(item)) != item for item in ids)):
        raise ValueError("--gpus must list 2, 4, 6, or 8 distinct GPU IDs")
    return value


def commands(args):
    stages = ORDER if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "train-victims":
            command = [ROOT / "scripts" / "prepare_all.py", "--gpus", args.gpus,
                       "--skip-recover-data"]
            if args.pairs:
                command += ["--pairs", *args.pairs]
            if args.text_python:
                command += ["--text-python", args.text_python]
            if args.vit_python:
                command += ["--vit-python", args.vit_python]
        elif stage == "victims":
            command = [HERE / "verify_victims.py", "--victim-root", str(args.victim_root)]
            if args.pairs:
                command += ["--pairs", *args.pairs]
        elif stage == "recover-data":
            command = [HERE / "generate_recover_data.py",
                       "--victim-root", str(args.victim_root),
                       "--recover-root", str(args.recover_root)]
            if args.pairs:
                command += ["--pairs", *args.pairs]
        elif stage == "baselines":
            command = [HERE / "run_baselines.py"]
        elif stage == "mobf":
            command = [HERE / "run_mobf.py"]
        elif stage == "attacks":
            command = [HERE / "run_attacks.py"]
        elif stage == "evaluate":
            command = [HERE / "evaluate_attacks.py", HERE / "summarize_attacks.py"]
        else:
            command = [HERE / "build_table3.py", HERE / "build_table5.py"]
        if stage in ("train-victims", "victims", "recover-data"):
            yield stage, [sys.executable, *map(str, command)]
        else:
            for script in command:
                yield stage, [sys.executable, str(script)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5")
    parser.add_argument("--query-gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--victim-root", type=Path, default=RESULTS)
    parser.add_argument("--recover-root", type=Path, default=RECOVER)
    parser.add_argument("--pairs", nargs="+", metavar="MODEL:DATASET")
    parser.add_argument("--text-python")
    parser.add_argument("--vit-python")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.victim_root = args.victim_root.expanduser().resolve()
    args.recover_root = args.recover_root.expanduser().resolve()
    try:
        args.gpus = validate_gpus(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    if args.pairs and args.stage not in ("victims", "train-victims", "recover-data"):
        parser.error("--pairs is supported only by victims, train-victims, and recover-data")
    if args.stage == "train-victims" and args.victim_root.resolve() != RESULTS.resolve():
        parser.error("train-victims writes to this checkout's results/; omit --victim-root")

    env = os.environ.copy()
    env["GOA_PIPELINE_GPUS"] = args.gpus
    env["GOA_QUERY_GPUS"] = str(args.query_gpus)
    env["GOA_WEIGHTS_ROOT"] = str(args.victim_root.expanduser().resolve())
    env["GOA_RECOVER_ROOT"] = str(args.recover_root)
    if args.text_python:
        env["GOA_TEXT_PYTHON"] = args.text_python
    if args.vit_python:
        env["GOA_VIT_PYTHON"] = args.vit_python
    print(f"[config] GPUs={args.gpus}; BERT/GPT-2 query GPUs per job={args.query_gpus}", flush=True)
    print(f"[config] Experiment directory: {ExperimentPaths(args.query_gpus).root}", flush=True)
    for stage, command in commands(args):
        print(f"[{stage}] {' '.join(command)}", flush=True)
        if not args.dry_run:
            if stage in ("baselines", "mobf", "attacks", "evaluate"):
                from generate_recover_data import require_recovery_files
                require_recovery_files(args.recover_root)
            subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
