# Clean版本

在本目录执行以下两步，即可从微调 victim 模型开始，运行完整的 Table 3 / Table 5 实验。

需要 NVIDIA GPU，以及 `install1.sh`（BERT、GPT-2、GPT-2 XL）和 `install2.sh`（ViT）两个 Conda 环境。

公开数据和预训练模型优先使用本地缓存，缺少时按训练代码下载。

## 1. 微调 victim 模型

```bash
python scripts/prepare_all.py --gpus 0,1,2,3 --skip-recover-data
```

这一步依次训练 12 个模型与数据集对的普通版和 TSQP 版，权重写入 `results/train_results/` 和 `results/tsqp_results/`。`--skip-recover-data` 让查询数据统一留给第二步生成，避免重复计算。

## 2. 生成查询数据并完成实验

```bash
python pipeline/run_pipeline.py --stage all --gpus 0,1,2,3
```

这一步使用对应的普通版 victim 生成 `data/table3_recover_data/`（如果没有），再运行 Black-box、M_obf、ArrowMatch/ArrowCloak、评估和制表。
结果保存在`experiments/dual_gpu/`中，最终表格位于各自的 `results/table3/table3.md`和 `results/table3/table5.md`。

两步的 `--gpus` 都接受 2、4、6、8 张不同的物理 GPU。
