import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WEIGHTS = Path(os.environ.get("GOA_WEIGHTS_ROOT", RESULTS)).expanduser().resolve()
RECOVER = Path(os.environ.get("GOA_RECOVER_ROOT", ROOT / "data" / "table3_recover_data")).expanduser().resolve()


def gpu_ids():
    value = os.environ.get("GOA_PIPELINE_GPUS", "0,1,2,3,4,5")
    if any(not x.isdecimal() or str(int(x)) != x for x in value.split(",")):
        raise ValueError("GOA_PIPELINE_GPUS requires canonical nonnegative GPU IDs")
    ids = tuple(int(x) for x in value.split(","))
    if len(ids) not in (2, 4, 6, 8) or len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("GOA_PIPELINE_GPUS requires 2, 4, 6, or 8 distinct GPU IDs")
    return ids


def query_gpus():
    value = os.environ.get("GOA_QUERY_GPUS", "2")
    if value not in ("1", "2"):
        raise ValueError("GOA_QUERY_GPUS must be 1 or 2")
    return int(value)


class ExperimentPaths:

    def __init__(self, count):
        if count not in (1, 2):
            raise ValueError("Expected 1 or 2 GPUs per text job")
        self.root = ROOT / "experiments" / ("single_gpu" if count == 1 else "dual_gpu")
        self.results = self.root / "results"
        self.tables = self.results / "table3"
        self.mobf = self.results / "mobf_query_finetune"
        self.run = self.results / "run"
        self.evaluate_tables = self.root / "evaluate_results" / "table3"
        self.evaluate_attacks = self.root / "evaluate_results" / "run"


OUTPUTS = ExperimentPaths(query_gpus())
TABLES = OUTPUTS.tables
MOBF = OUTPUTS.mobf
RUN = OUTPUTS.run
EVALUATE_TABLES = OUTPUTS.evaluate_tables
EVALUATE_ATTACKS = OUTPUTS.evaluate_attacks


def job_gpus(arch, available):
    selected = gpu_ids()
    if arch == "gpt2xl":
        pair = selected[:2]
        return pair if set(pair).issubset(available) else None
    needed = query_gpus() if arch in ("bert", "gpt2") else 1
    free = tuple(gpu for gpu in selected if gpu in available)
    return free[:needed] if len(free) >= needed else None


def python_executable(vision=False):
    override = os.environ.get("GOA_VIT_PYTHON" if vision else "GOA_TEXT_PYTHON")
    if override:
        path = Path(override).expanduser()
    else:
        base = subprocess.check_output(["conda", "info", "--base"], text=True).strip()
        name = "game-of-arrows2" if vision else "game-of-arrows1"
        path = Path(base) / "envs" / name / "bin" / "python"
    if not path.is_file():
        raise FileNotFoundError(f"Python environment not found: {path}")
    return str(path)
