import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch


METHODS = ("soter", "tsqp", "translinkguard", "tempo", "shadownet")
from config import WEIGHTS as PUBLIC, RECOVER


def obfuscate(model, pre_model, method, functions):
    if method == "soter":
        return functions.ob_soter(model, pre_model)[0]
    return getattr(functions, "ob_" + method)(model)[0]


def run_text(args, output):
    import evaluate
    from datasets import load_dataset
    from transformers import (
        AutoModelForSequenceClassification,
        GPT2ForSequenceClassification,
        TrainingArguments,
        Trainer,
    )

    if args.arch == "bert":
        from utils import methods as functions
        from utils.utils import prepare_data, set_seed, init_obfus_model
        base_name, folder, batch_size = "bert-base-cased", "bert", 32
    elif args.arch == "gpt2":
        from utils import methods_gpt2 as functions
        from utils.utils_gpt2 import prepare_data, set_seed, init_obfus_model
        base_name, folder, batch_size = "gpt2", "gpt2_base", 32
    else:
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import load_file
        from utils import methods_gpt2_xl as functions
        from utils.utils_gpt2_xl import prepare_data, set_seed, adjust_lora_model
        base_name, folder, batch_size = "gpt2-xl", "gpt2_xl", 4

    set_seed()
    num_labels = 3 if args.dataset == "mnli" else 2
    sentence_keys = {
        "mnli": ("premise", "hypothesis"),
        "qqp": ("question1", "question2"),
        "qnli": ("question", "sentence"),
        "sst2": ("sentence", None),
    }
    trainset, evalset, tokenizer = prepare_data(
        args.dataset, base_name,
        "validation_matched" if args.dataset == "mnli" else "validation",
        *sentence_keys[args.dataset], 512,
    )
    del trainset
    query_file = RECOVER / folder / args.dataset / "recover_data.json"
    query_set = load_dataset("json", data_files=str(query_file))["train"]
    checkpoint = PUBLIC / ("tsqp_results" if args.method == "tsqp" else "train_results") / folder / args.dataset / "final_checkpoint"

    if args.arch == "gpt2xl":
        config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1,
                            target_modules=["c_fc", "c_attn", "c_proj"])
        weight1 = load_file(str(checkpoint / "model-00001-of-00002.safetensors"))
        weight2 = load_file(str(checkpoint / "model-00002-of-00002.safetensors"))
        model = adjust_lora_model(base_name, config, num_labels, weight1, weight2)
        del weight1, weight2
        pre_model = GPT2ForSequenceClassification.from_pretrained(base_name, num_labels=num_labels) if args.method == "soter" else None
    else:
        load_args = argparse.Namespace(weight_dir=str(PUBLIC / "train_results" / folder / args.dataset / "final_checkpoint"),
                                       weight_dir_tsqp=str(PUBLIC / "tsqp_results" / folder / args.dataset / "final_checkpoint"))
        model = init_obfus_model(load_args, num_labels, args.method)
        model_class = AutoModelForSequenceClassification if args.arch == "bert" else GPT2ForSequenceClassification
        pre_model = model_class.from_pretrained(base_name, num_labels=num_labels) if args.method == "soter" else None
    if args.arch != "bert":
        model.config.pad_token_id = tokenizer.pad_token_id
    model = obfuscate(model, pre_model, args.method, functions)
    del pre_model
    if args.arch == "gpt2xl":
        set_seed()
        model = get_peft_model(model, config).model
        model.config.pad_token_id = tokenizer.pad_token_id
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("trainable_parameters", trainable_parameters, flush=True)

    metric = evaluate.load("glue", args.dataset)

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        return metric.compute(predictions=predictions.argmax(axis=-1), references=labels)

    train_args = TrainingArguments(
        output_dir=str(output / "trainer"), eval_strategy="no", save_strategy="no",
        logging_strategy="epoch", learning_rate=1e-5,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
        num_train_epochs=3, weight_decay=1e-4, dataloader_num_workers=4,
        seed=42, report_to=[],
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=query_set,
                      eval_dataset=evalset, tokenizer=tokenizer,
                      compute_metrics=compute_metrics)
    train_result = trainer.train()
    result = trainer.evaluate()
    return {
        "accuracy_percent": 100 * result["eval_accuracy"],
        "eval_loss": result["eval_loss"],
        "query_samples": len(query_set), "eval_samples": len(evalset),
        "train_loss": train_result.training_loss,
        "epochs": 3, "learning_rate": 1e-5, "batch_size_per_device": batch_size,
        "trainable_parameters": trainable_parameters,
        "checkpoint": str(checkpoint),
    }


def run_vit(args, output):
    import timm
    from utils import methods_vit as functions
    from utils.utils_vit import (eval as evaluate_model, load_finetune_dataloader,
                                 prepare_data, set_seed)

    set_seed()
    num_classes = {"cifar_10": 10, "cifar_100": 100, "food101": 101}[args.dataset]
    checkpoint = PUBLIC / ("tsqp_results" if args.method == "tsqp" else "train_results") / "ViT" / args.dataset / "ckpt.t7"
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=num_classes)
    model.load_state_dict(torch.load(str(checkpoint), map_location="cpu")["model"])
    pre_model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=num_classes) if args.method == "soter" else None
    model = obfuscate(model, pre_model, args.method, functions)
    del pre_model

    data_args = argparse.Namespace(dataset=args.dataset, bs=128)
    _, testloader, _ = prepare_data(str(ROOT / "data" / "datasets"), data_args, 224)
    query_dir = RECOVER / "ViT" / args.dataset
    query_loader = load_finetune_dataloader(str(query_dir), batch_size=32)
    device = torch.device("cuda:0")
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    criterion = torch.nn.CrossEntropyLoss()
    epoch_losses = []
    for epoch in range(10):
        model.train()
        total_loss = 0.0
        for images, labels in query_loader:
            images, labels = images.to(device), labels.to(device)
            if images.size(-1) != 224:
                images = torch.nn.functional.interpolate(images, size=(224, 224))
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        epoch_losses.append(total_loss / len(query_loader))
        print("epoch", epoch + 1, "train_loss", epoch_losses[-1], flush=True)
    eval_loss, accuracy = evaluate_model(model, testloader, criterion, device)
    return {
        "accuracy_percent": accuracy, "eval_loss": eval_loss,
        "query_samples": len(query_loader.dataset), "eval_samples": len(testloader.dataset),
        "epoch_train_losses": epoch_losses,
        "epochs": 10, "learning_rate": 1e-3, "batch_size_per_device": 32,
        "checkpoint": str(checkpoint),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("bert", "gpt2", "gpt2xl", "vit"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = run_vit(args, args.output) if args.arch == "vit" else run_text(args, args.output)
    result.update({"arch": args.arch, "dataset": args.dataset, "method": args.method})
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("FINAL_METRICS", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
