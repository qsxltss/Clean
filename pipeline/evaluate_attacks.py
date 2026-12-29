import json
import subprocess
import time
from pathlib import Path

import run_attacks as attacks
from config import EVALUATE_ATTACKS, OUTPUTS


ROOT = attacks.ROOT
RUN = attacks.RUN
MODELS = (
    ("vit", ("cifar_10", "cifar_100", "food101")),
    ("bert", ("mnli", "qqp", "qnli", "sst2")),
    ("gpt2", ("mnli", "qqp", "qnli", "sst2")),
    ("gpt2xl", ("sst2",)),
)


def ready(model, dataset):
    jobs = [(model, dataset, method) for method in (*attacks.OBFUSCATIONS, "arrowcloak")]
    for job in jobs:
        if attacks.completed(job):
            attacks.link_final_checkpoint(job)
    return all(attacks.completed(job) for job in jobs)


def command(model, dataset, gpu):
    script = {
        "vit": "evaluate_model_vit.py",
        "bert": "evaluate_model.py",
        "gpt2": "evaluate_model_gpt2.py",
        "gpt2xl": "evaluate_model_gpt2_xl.py",
    }[model]
    args = [
        attacks.PY_VIT if model == "vit" else attacks.PY_TEXT,
        "-u", str(ROOT / "code" / script),
        "--dataset", dataset,
        "--weight_dir", str(attacks.PUBLIC / "train_results"),
        "--recover_data_dir", str(attacks.RECOVER),
        "--weight_dir_tsqp", str(attacks.PUBLIC / "tsqp_results"),
        "--output_dir", str(EVALUATE_ATTACKS),
        "--experiment_results", str(OUTPUTS.results),
        "--result_of_whitebox_model", "false",
        "--result_of_blackbox_model", "false",
        "--result_of_obfus_model", "false",
        "--result_of_recover_model", "true",
        "--result_of_arrowcloak_model", "true",
    ]
    if model != "vit":
        args += ["--gpus", str(gpu)]
    if model == "bert":
        args += ["--model", "bert-base-cased"]
    elif model == "gpt2":
        args += ["--model", "gpt2"]
    return args


def main():
    pending = [(model, dataset) for model, datasets in MODELS for dataset in datasets]
    active = {}
    report = RUN / "evaluation_status.jsonl"
    with report.open("a") as status_log:
        while pending or active:
            available = attacks.free_gpus() - {
                int(part) for _, _, assigned, _, _ in active.values()
                for part in str(assigned).split(",")
            }
            for gpu in [attacks.XL_GPUS, *attacks.SINGLES]:
                assigned_ids = {int(part) for part in str(gpu).split(",")}
                if not assigned_ids.issubset(available):
                    continue
                for index, (model, dataset) in enumerate(pending):
                    if (model == "gpt2xl") != (gpu == attacks.XL_GPUS):
                        continue
                    if not ready(model, dataset):
                        continue
                    name = f"eval_{model}_{dataset}"
                    log = RUN / "logs" / f"{name}.log"
                    exit_file = RUN / "logs" / f"{name}.exit"
                    if exit_file.exists() and exit_file.read_text().strip() == "0":
                        pending.pop(index)
                        break
                    pending.pop(index)
                    output = log.open("w")
                    args = command(model, dataset, gpu)
                    process = subprocess.Popen(args, cwd=ROOT, env=attacks.environment(gpu), stdout=output, stderr=subprocess.STDOUT)
                    active[process.pid] = (model, dataset, gpu, process, output)
                    available -= assigned_ids
                    status_log.write(json.dumps({"event": "start", "job": name, "gpu": gpu, "pid": process.pid, "time": time.time(), "command": args}) + "\n")
                    status_log.flush()
                    break
            for pid, (model, dataset, gpu, process, output) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                output.close()
                name = f"eval_{model}_{dataset}"
                (RUN / "logs" / f"{name}.exit").write_text(f"{code}\n")
                status_log.write(json.dumps({"event": "finish", "job": name, "gpu": gpu, "exit_code": code, "time": time.time()}) + "\n")
                status_log.flush()
                del active[pid]
            if pending and not active and all(attacks.paths(job)[2].exists() for job in attacks.make_jobs()):
                missing = [(model, dataset) for model, dataset in pending if not ready(model, dataset)]
                if missing:
                    raise RuntimeError(f"Attack checkpoints incomplete: {missing}")
            time.sleep(5)


if __name__ == "__main__":
    main()
