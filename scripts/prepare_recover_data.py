import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare_text(family, dataset, folder, checkpoint):
    from transformers import AutoModelForSequenceClassification, GPT2ForSequenceClassification

    if family == "bert":
        from utils.utils import prepare_data, prepare_recover_data, set_seed
        model_id, name, batch = "bert-base-cased", "bert", 32
    elif family == "gpt2":
        from utils.utils_gpt2 import prepare_data, prepare_recover_data, set_seed
        model_id, name, batch = "gpt2", "gpt2_base", 32
    else:
        from utils.utils_gpt2_xl import prepare_data, prepare_recover_data, set_seed
        model_id, name, batch = "gpt2-xl", "gpt2_xl", 4

    keys = {
        "mnli": ("premise", "hypothesis"),
        "qqp": ("question1", "question2"),
        "qnli": ("question", "sentence"),
        "sst2": ("sentence", None),
    }
    first, second = keys[dataset]
    validation = "validation_matched" if dataset == "mnli" else "validation"
    trainset, _, tokenizer = prepare_data(dataset, model_id, validation, first, second, 512)
    set_seed()
    if family == "bert":
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=3 if dataset == "mnli" else 2)
    elif family == "gpt2":
        model = GPT2ForSequenceClassification.from_pretrained(checkpoint, num_labels=3 if dataset == "mnli" else 2)
        model.config.pad_token_id = tokenizer.pad_token_id
    else:
        from peft import LoraConfig
        from safetensors.torch import load_file
        from utils.utils_gpt2_xl import adjust_lora_model
        first_shard = load_file(str(checkpoint / "model-00001-of-00002.safetensors"))
        second_shard = load_file(str(checkpoint / "model-00002-of-00002.safetensors"))
        config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1,
                            target_modules=["c_fc", "c_attn", "c_proj"])
        model = adjust_lora_model(model_id, config, 2, first_shard, second_shard)
        model.config.pad_token_id = tokenizer.pad_token_id
    prepare_recover_data(model, trainset, batch, str(folder / "recover_data.json"), ratio=0.01)


def prepare_vit(dataset, folder, checkpoint):
    import timm
    import torch
    from types import SimpleNamespace
    from utils.utils_vit import prepare_data, prepare_recover_data, set_seed

    classes = {"cifar_10": 10, "cifar_100": 100, "food101": 101}[dataset]
    set_seed()
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=classes)
    model.load_state_dict(torch.load(checkpoint / "ckpt.t7", map_location="cpu")["model"])
    loader, _, _ = prepare_data(str(ROOT / "data" / "datasets"), SimpleNamespace(dataset=dataset, bs=128), 224)
    device = torch.device("cuda:0")
    prepare_recover_data(model, loader, classes, device, str(folder), ratio=0.01)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True, choices=("bert", "gpt2", "gpt2_xl", "vit"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    tasks = {"bert": ("mnli", "qqp", "qnli", "sst2"),
             "gpt2": ("mnli", "qqp", "qnli", "sst2"),
             "gpt2_xl": ("sst2",), "vit": ("cifar_10", "cifar_100", "food101")}
    if args.dataset not in tasks[args.family]:
        parser.error(f"Unsupported model-dataset pair: {args.family}:{args.dataset}")
    name = {"bert": "bert", "gpt2": "gpt2_base", "gpt2_xl": "gpt2_xl", "vit": "ViT"}[args.family]
    checkpoint = (args.checkpoint_dir or ROOT / "results" / "train_results" / name / args.dataset /
                  ("" if args.family == "vit" else "final_checkpoint")).expanduser().resolve()
    expected = checkpoint / ("ckpt.t7" if args.family == "vit" else "config.json")
    if not expected.is_file():
        parser.error(f"Checkpoint not found: {expected}")
    folder = (args.output_dir or ROOT / "data" / "recover_data" / name / args.dataset).expanduser().resolve()
    output = folder / ("recover_dataset.pth" if args.family == "vit" else "recover_data.json")
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")
    folder.mkdir(parents=True, exist_ok=True)
    if args.family == "vit":
        prepare_vit(args.dataset, folder, checkpoint)
    else:
        prepare_text(args.family, args.dataset, folder, checkpoint)


if __name__ == "__main__":
    main()
