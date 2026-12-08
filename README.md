# AIAA2205 图像描述期末项目

本项目为输入图片生成英文描述。最终模型集成了分别使用 280 和 336 像素输入的 DINOv2-S 图像编码器，并搭配从零训练的 SwiGLU–RoPE Transformer 解码器。项目报告记录的验证集 MiniLM 平均余弦相似度为 0.709080。

| 路径 | 内容 |
| --- | --- |
| [代码](code/) | 训练、推理和评估脚本及依赖 |
| [模型](model/) | 最终模型权重（167.98 MB）、词表和模型说明 |
| [实验记录](experiments/) | 验证集预测、对照实验和解码搜索结果 |
| [报告](report.pdf) | 项目报告及[LaTeX 源文件](report_build/) |
| [测试集预测](test_predictions.csv) | 2,625 张测试图片的描述 |

## 运行推理

安装 Git LFS 后克隆仓库。在仓库根目录执行以下命令，将图片目录换成你自己的路径。

```sh
git lfs pull
python -m pip install -r code/requirements.txt
python code/train_and_predict.py --mode predict --checkpoint model/final_model.pt --test-dir path/to/images --output predictions.csv
```

从课程渠道获取数据后，可按[代码说明](code/README.md)使用交付权重完成推理，或运行 `python code/train_and_predict.py --mode full --data-root <课程数据目录>`，从训练集重新训练两条分支、验证、导出集成检查点并生成测试预测。每次复训生成一个单独的运行目录。代码说明记录了 336 像素分支的配置证据和复训参数。
