# AIAA2205 图像描述期末项目

本项目为输入图片生成英文描述。最终模型集成了分别使用 280 和 336 像素输入的 DINOv2-S 图像编码器，并搭配从零训练的 SwiGLU–RoPE Transformer 解码器。在匹配环境与推理设置（CUDA `bfloat16`、`--batch-size 64`）下，交付模型在 2,500 张验证图片上的官方 `all-MiniLM-L6-v2` 平均余弦相似度复现为 **0.709080**（与历史验证预测 `2,500/2,500` 逐条一致）；在 `--mode full` 从头双分支复训流程下达到 **0.708761**（`CIDEr-D=3.3072`）。

| 路径 | 内容 |
| --- | --- |
| [代码](code/) | 训练、推理、评估与核验脚本及依赖 |
| [模型](model/) | 最终模型权重（167.98 MB，内嵌词表）、独立导出词表 `vocab.json` 和模型说明 |
| [实验记录](experiments/) | 验证集预测、对照实验、完整复训存档与精度/设备核验报告 |
| [报告](report.pdf) | 项目报告及 [LaTeX 源文件](report_build/) |
| [测试集预测](test_predictions.csv) | 2,625 张测试图片的离线描述（由 `model/final_model.pt` 生成） |

## 运行推理与验证

在仓库根目录激活本地 Conda `torch` 环境后执行以下离线命令（设置 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1` 可完全离线运行）：

```sh
python -m pip install -r code/requirements.txt
python code/train_and_predict.py --mode predict --checkpoint model/final_model.pt --test-dir Test --output test_predictions.csv --batch-size 64
python code/train_and_predict.py --mode verify-val --data-root . --checkpoint model/final_model.pt --output reproduction/verified_val.csv --batch-size 64
```

注：`model/final_model.pt` 已内嵌词表、`Dinov2WithRegistersConfig` 字典、解码超参数及训练集 IDF 统计量，推理时不依赖外部 `model/vocab.json`（后者为同步导出的独立 JSON 副本）。

运行 `python code/train_and_predict.py --mode full --data-root . --batch-size 32` 可在 `reproduction/run-*` 目录下重新缓存特征、从头训练两条分支、导出新集成权重并生成验证与测试预测。关于 336 像素分支的原始配置证据、重建超参数、精度/设备差异及复训对照结果，请参见 [代码说明](code/README.md) 与 [核验总结](experiments/verification_summary.md)。
