# AIAA2205 图像描述期末项目

本项目用冻结的 ResNet-18 提取图像特征，检索五条候选描述，再通过带门控注意力的 GRU 生成英文描述。最终模型在 2,500 张验证图片上的平均 MiniLM 余弦相似度为 **0.526008**，并为 2,625 张测试图片生成了预测。

| 路径 | 内容 |
| --- | --- |
| [`code/`](code/) | 训练、推理、评估代码及配置 |
| [`model/`](model/) | 最终推理权重、模型说明和 SHA-256 |
| [`report.pdf`](report.pdf) | 英文项目报告 |
| [`test_predictions.csv`](test_predictions.csv) | 最终测试集预测 |
| [`artifacts/`](artifacts/) | 模型选型、对比结果、训练指标及报告源文件 |

## 运行推理

在仓库根目录使用已安装 PyTorch 的 Python 环境。将 `path/to/images` 换成待处理的图片目录。

```sh
python -m pip install -r code/requirements.txt
python code/train_and_predict.py predict --checkpoint model/final_model.pt --images path/to/images --device cpu --output predictions.csv
```

训练、课程测试集复现和打包命令见 [代码说明](code/README.md)。使用课程数据时，从课程渠道获取资料并解压到仓库根目录的 `AIAA2205Project/`。课程原始资料、训练缓存、中间权重和 Canvas 提交 ZIP 保存在本地。实验记录中引用的部分中间文件需按对应流程重新生成。
