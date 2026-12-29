import json
import os
import subprocess
import time
from pathlib import Path


from config import ROOT, OUTPUTS, WEIGHTS as PUBLIC, RECOVER, RUN, gpu_ids, job_gpus, python_executable
PY_TEXT = python_executable()
PY_VIT = python_executable(True)
OBFUSCATIONS = ("translinkguard", "tsqp", "soter", "shadownet", "tempo")
SINGLES = list(gpu_ids())
XL_GPUS = ",".join(map(str, gpu_ids()[:2]))


def make_jobs():
    jobs = []
    models = (
        ("vit", ("cifar_10", "cifar_100", "food101")),
        ("bert", ("mnli", "qqp", "qnli", "sst2")),
        ("gpt2", ("mnli", "qqp", "qnli", "sst2")),
        ("gpt2xl", ("sst2",)),
    )
    for method in (*OBFUSCATIONS, "arrowcloak"):
        for model, datasets in models:
            for dataset in datasets:
                jobs.append((model, dataset, method))
    return jobs


def paths(job):
    model, dataset, method = job
    name = f"{model}_{method}_{dataset}"
    log = RUN / "logs" / f"{name}.log"
    status = RUN / "logs" / f"{name}.exit"
    model_dir = {"vit": "ViT", "bert": "bert", "gpt2": "gpt2_base", "gpt2xl": "gpt2_xl"}[model]
    result_kind = "arrowcloak_results" if method == "arrowcloak" else "arrowmatch_results"
    result = OUTPUTS.results / result_kind / model_dir / method / dataset
    checkpoint = result / ("ckpt.t7" if model == "vit" else "final_checkpoint")
    return name, log, status, checkpoint


def command(job, gpu):
    model, dataset, method = job
    name, _, _, _ = paths(job)
    script = {
        "vit": ("arrowcloak_vit.py" if method == "arrowcloak" else "arrowmatch_vit.py"),
        "bert": ("arrowcloak.py" if method == "arrowcloak" else "arrowmatch.py"),
        "gpt2": ("arrowcloak_gpt2.py" if method == "arrowcloak" else "arrowmatch_gpt2.py"),
        "gpt2xl": ("arrowcloak_gpt2_xl.py" if method == "arrowcloak" else "arrowmatch_gpt2_xl.py"),
    }[model]
    result_kind = "arrowcloak_results" if method == "arrowcloak" else "arrowmatch_results"
    args = [
        PY_VIT if model == "vit" else PY_TEXT,
        "-u", str(ROOT / "code" / script),
        "--dataset", dataset,
        "--restore_dir", str(OUTPUTS.results / result_kind),
        "--weight_dir", str(PUBLIC / "train_results"),
        "--recover_data_dir", str(RECOVER),
        "--output_dir", str(RUN / "tmp" / name),
    ]
    if method != "arrowcloak" or model == "vit":
        args += ["--weight_dir_tsqp", str(PUBLIC / "tsqp_results")]
    if method != "arrowcloak":
        args += ["--obfus", method]
    if model != "vit":
        args += ["--gpus", str(gpu), "--obfus_dir", str(RUN / "tmp" / name / "obfus")]
    if model == "bert":
        args += ["--model", "bert-base-cased"]
    elif model == "gpt2":
        args += ["--model", "gpt2"]
    return args


def environment(gpu):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "HF_HOME": str(ROOT / "data" / "hf"),
        "HF_DATASETS_CACHE": str(ROOT / "data" / "hf" / "datasets"),
        "HF_MODULES_CACHE": str(ROOT / "data" / "hf" / "modules"),
        "HF_EVALUATE_CACHE": str(ROOT / "data" / "hf" / "evaluate"),
        "MPLCONFIGDIR": str(ROOT / "data" / "cache" / "matplotlib"),
    })
    return env


def completed(job):
    _, _, status, checkpoint = paths(job)
    return status.exists() and status.read_text().strip() == "0" and checkpoint.exists()


def link_final_checkpoint(job):
    model, _, _ = job
    _, _, _, checkpoint = paths(job)
    if model == "vit" or checkpoint.exists():
        return
    candidates = sorted(
        checkpoint.parent.glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    if candidates:
        checkpoint.symlink_to(candidates[-1].name, target_is_directory=True)


def free_gpus():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return {index for index, line in enumerate(result.stdout.splitlines())
            if index in gpu_ids() and int(line.strip()) < 500}


def main():
    for folder in (RUN / "logs", RUN / "tmp", OUTPUTS.results / "arrowmatch_results", OUTPUTS.results / "arrowcloak_results"):
        folder.mkdir(parents=True, exist_ok=True)
    excluded = set(filter(None, os.getenv("GOA_EXCLUDE_JOBS", "").split(",")))
    pending = [job for job in make_jobs() if not completed(job) and paths(job)[0] not in excluded]
    active = {}
    report = RUN / "status.jsonl"
    with report.open("a") as status_log:
        while pending or active:
            available = free_gpus() - {
                int(part) for _, assigned, _, _ in active.values()
                for part in str(assigned).split(",")
            }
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
                gpu = ",".join(map(str, assigned))
                name, log, status, _ = paths(job)
                status.unlink(missing_ok=True)
                log.parent.mkdir(parents=True, exist_ok=True)
                output = log.open("w")
                args = command(job, gpu)
                process = subprocess.Popen(args, cwd=ROOT, env=environment(gpu), stdout=output, stderr=subprocess.STDOUT)
                active[process.pid] = (job, gpu, process, output)
                available -= set(assigned)
                entry = {"event": "start", "job": name, "gpu": gpu, "pid": process.pid, "time": time.time(), "command": args}
                status_log.write(json.dumps(entry) + "\n")
                status_log.flush()
            for pid, (job, gpu, process, output) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                output.close()
                if code == 0:
                    link_final_checkpoint(job)
                name, _, status, checkpoint = paths(job)
                status.write_text(f"{code}\n")
                entry = {"event": "finish", "job": name, "gpu": gpu, "exit_code": code, "checkpoint": checkpoint.exists(), "time": time.time()}
                status_log.write(json.dumps(entry) + "\n")
                status_log.flush()
                del active[pid]
            time.sleep(5)


if __name__ == "__main__":
    main()
