import json
import os
import re
import subprocess
import time
from pathlib import Path

from config import ROOT, MOBF as HERE, RUN, gpu_ids, job_gpus, python_executable
ONE = Path(__file__).resolve().parent / "mobf_one.py"
PY_TEXT = python_executable()
PY_VIT = python_executable(True)
METHODS = ("soter", "tsqp", "translinkguard", "tempo", "shadownet")
MODELS = (
    ("bert", ("mnli", "qqp", "qnli", "sst2")),
    ("gpt2", ("mnli", "qqp", "qnli", "sst2")),
    ("vit", ("cifar_10", "cifar_100", "food101")),
    ("gpt2xl", ("sst2",)),
)


def jobs():
    return [(arch, dataset, method) for arch, datasets in MODELS
            for dataset in datasets for method in METHODS]


def job_dir(job):
    return HERE / "_".join(job)


def external_in_progress():
    result = subprocess.run(["ps", "axww", "-o", "args="],
                            capture_output=True, text=True, check=True)
    pattern = re.compile(r"mobf_one\.py --arch (\w+) --dataset (\w+) --method (\w+)")
    return {tuple(match.groups()) for line in result.stdout.splitlines()
            if f"--output {HERE}/" in line and (match := pattern.search(line))}


def free_external_gpus():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return {index for index, line in enumerate(result.stdout.splitlines())
            if index in gpu_ids() and int(line.strip()) < 1000}


def start(job, gpus, events):
    arch, dataset, method = job
    directory = job_dir(job)
    directory.mkdir(parents=True, exist_ok=True)
    command = [PY_VIT if arch == "vit" else PY_TEXT, "-u", str(ONE),
               "--arch", arch, "--dataset", dataset, "--method", method,
               "--output", str(directory)]
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "HF_HOME": str(ROOT / "data" / "hf"),
        "HF_DATASETS_CACHE": str(ROOT / "data" / "hf" / "datasets"),
        "HF_MODULES_CACHE": str(ROOT / "data" / "hf" / "modules"),
        "HF_EVALUATE_CACHE": str(ROOT / "data" / "hf" / "evaluate"),
        "MPLCONFIGDIR": str(ROOT / "data" / "cache" / "matplotlib"),
    })
    log = (directory / "run.log").open("w")
    process = subprocess.Popen(command, cwd=str(ROOT), env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    event = {"event": "start", "job": list(job), "gpu": list(gpus),
             "pid": process.pid, "time": time.time()}
    events.write(json.dumps(event) + "\n")
    events.flush()
    return process, log


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    external = external_in_progress()
    print("already_running", sorted(external), flush=True)
    pending = [job for job in jobs()
               if not (job_dir(job) / "metrics.json").exists() and job not in external]
    active = {}
    with (HERE / "events.jsonl").open("a") as events:
        while pending or active:
            externally_free = free_external_gpus()
            busy = {gpu for _, gpus, _, _ in active.values() for gpu in gpus}
            available = externally_free - busy
            while available and pending:
                index = next((i for i in sorted(range(len(pending)),
                                                 key=lambda i: pending[i][0] != "gpt2xl")
                              if job_gpus(pending[i][0], available) is not None
                              and not any((other[0], other[1]) == (pending[i][0], pending[i][1])
                                          for other, _, _, _ in active.values())), None)
                if index is None:
                    break
                job = pending.pop(index)
                assigned = job_gpus(job[0], available)
                process, log = start(job, assigned, events)
                active[process.pid] = (job, assigned, process, log)
                available -= set(assigned)
            for pid, (job, gpus, process, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                event = {"event": "finish", "job": list(job), "gpu": list(gpus),
                         "exit_code": code, "time": time.time(),
                         "has_metrics": (job_dir(job) / "metrics.json").exists()}
                events.write(json.dumps(event) + "\n")
                events.flush()
                print(event, flush=True)
                del active[pid]
            if pending or active:
                time.sleep(10)
    failures = [job for job in jobs() if not (job_dir(job) / "metrics.json").exists()]
    print("completed", len(jobs()) - len(failures), "of", len(jobs()), flush=True)
    if failures:
        print("failed", failures, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
