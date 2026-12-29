import json
import os
import subprocess
import time
from pathlib import Path

import build_table3

from config import ROOT, WEIGHTS as PUBLIC, RECOVER, TABLES as HERE, EVALUATE_TABLES as EVAL, RUN, gpu_ids, job_gpus, python_executable
PY_TEXT = python_executable()
PY_VIT = python_executable(True)
CACHE = ROOT / "data" / "hf"


def jobs():
    return [(arch, dataset, folder) for arch, _, folder, datasets in build_table3.MODELS
            for dataset, _ in datasets]


def complete(job):
    _, dataset, folder = job
    directory = EVAL / folder / dataset
    return all(build_table3.baseline_accuracy(directory / f"{kind}_results.txt") is not None
               for kind in ("whitebox", "blackbox"))


def free_gpus():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                             "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return {i for i, line in enumerate(result.stdout.splitlines())
            if i in gpu_ids() and int(line.strip()) < 1000}


def start(job, gpu_ids, events):
    arch, dataset, folder = job
    directory = EVAL / folder / dataset
    directory.mkdir(parents=True, exist_ok=True)
    script = {"vit": "evaluate_model_vit.py", "bert": "evaluate_model.py",
              "gpt2": "evaluate_model_gpt2.py", "gpt2xl": "evaluate_model_gpt2_xl.py"}[arch]
    arguments = [PY_VIT if arch == "vit" else PY_TEXT, "-u", str(ROOT / "code" / script),
                 "--dataset", dataset, "--weight_dir", str(PUBLIC / "train_results"),
                 "--weight_dir_tsqp", str(PUBLIC / "tsqp_results"),
                 "--output_dir", str(EVAL), "--recover_data_dir", str(RECOVER),
                 "--result_of_whitebox_model", "true" if build_table3.baseline_accuracy(directory / "whitebox_results.txt") is None else "false",
                 "--result_of_blackbox_model", "true" if build_table3.baseline_accuracy(directory / "blackbox_results.txt") is None else "false",
                 "--result_of_obfus_model", "false", "--result_of_recover_model", "false",
                 "--result_of_arrowcloak_model", "false"]
    if arch != "vit":
        arguments += ["--gpus", ",".join(map(str, gpu_ids))]
    if arch == "bert":
        arguments += ["--model", "bert-base-cased"]
    elif arch == "gpt2":
        arguments += ["--model", "gpt2"]
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)),
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "HF_HOME": str(CACHE),
        "HF_DATASETS_CACHE": str(CACHE / "datasets"),
        "HF_MODULES_CACHE": str(CACHE / "modules"),
        "HF_EVALUATE_CACHE": str(CACHE / "evaluate"),
        "MPLCONFIGDIR": str(CACHE / "matplotlib"),
    })
    log = (HERE / f"{arch}_{dataset}.log").open("w")
    process = subprocess.Popen(arguments, cwd=ROOT, env=environment,
                               stdout=log, stderr=subprocess.STDOUT)
    event = {"event": "start", "job": list(job), "gpu": list(gpu_ids),
             "pid": process.pid, "time": time.time(), "command": arguments}
    events.write(json.dumps(event) + "\n")
    events.flush()
    print(event, flush=True)
    return process, log


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    pending = [job for job in jobs() if not complete(job)]
    active = {}
    attempts = {job: 0 for job in pending}
    with (HERE / "events.jsonl").open("a") as events:
        while pending or active:
            available = free_gpus() - {gpu for _, assigned, _, _ in active.values() for gpu in assigned}
            while available and pending:
                index = next((i for i in sorted(range(len(pending)),
                                                 key=lambda i: pending[i][0] != "gpt2xl")
                              if job_gpus(pending[i][0], available) is not None), None)
                if index is None:
                    break
                job = pending.pop(index)
                assigned = job_gpus(job[0], available)
                attempts[job] += 1
                process, log = start(job, assigned, events)
                active[process.pid] = (job, assigned, process, log)
                available -= set(assigned)
            for pid, (job, assigned, process, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                ok = code == 0 and complete(job)
                event = {"event": "finish", "job": list(job), "gpu": list(assigned),
                         "exit_code": code, "complete": ok, "time": time.time()}
                events.write(json.dumps(event) + "\n")
                events.flush()
                print(event, flush=True)
                del active[pid]
                if build_table3.RECOVERY.is_file():
                    build_table3.main()
                if not ok and attempts[job] < 2:
                    pending.append(job)
            if pending or active:
                time.sleep(10)
    if build_table3.RECOVERY.is_file():
        build_table3.main()
    missing = [job for job in jobs() if not complete(job)]
    print(f"completed {len(jobs()) - len(missing)}/{len(jobs())} baseline pairs", flush=True)
    if missing:
        print("missing", missing, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
