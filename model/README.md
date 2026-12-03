# AIAA2205 最终模型

`final_model.pt` 来自 `G1_seed2205` 第 12 轮（第 2,256 步）。在全部 2,500 张验证图上的平均 MiniLM 余弦相似度为 **0.526008427**。文件为 **95,781,231 字节**，总参数 16,910,444 个，其中训练期间更新 5,733,932 个。

权重 SHA-256 为 `96873caf2be58d70a87e6701f070839e8e499a6dde2a97ee3ea9d4379bd5fb6d`。

模型包含冻结的 ImageNet ResNet-18、图像及候选文本双路注意力、门控 GRU 生成器，以及来自 12,000 张训练图的 Top-5 检索库。检索库 SHA-256 指纹为 `8f55fc9aac5fc4e9be3d76b079bc4b91174c8c5ffd15e237576a5134616ce0b1`。图片转为 RGB，短边缩放到 256 后中心裁剪至 224，并按 ImageNet 均值及标准差归一化。解码从 BOS 以 greedy 方式生成，屏蔽 PAD、BOS 和 UNK，至少输出一个正文词，最多输出 30 个正文词。预处理、词表与解码配置保存在 checkpoint 中。

在解包后的 `Group_...` 根目录执行。先准备 `code/requirements.txt` 中的依赖。`$courseRoot` 指向本机含 `Test/` 的课程资料目录。正式 CSV 使用 CUDA、batch size 64 和 PyTorch 2.14.1+cu130 生成。

```powershell
$courseRoot = 'C:\path\to\AIAA2205Project'
$modelSha = '96873caf2be58d70a87e6701f070839e8e499a6dde2a97ee3ea9d4379bd5fb6d'
conda run --no-capture-output -n torch python -u code/train_and_predict.py predict --checkpoint model/final_model.pt --split test --data-root "$courseRoot" --device cuda --batch-size 64 --expect-checkpoint-sha256 $modelSha --output test_predictions_rebuilt.csv
conda run --no-capture-output -n torch python -u code/train_and_predict.py validate-predictions --data-root "$courseRoot" --predictions test_predictions_rebuilt.csv
```

测试 CSV 的 SHA-256 为 `8848ffd9b88f5f712a7fc900f80892014ff8cc4e8380d92a642bbff7f60826bb`。可指定 `--device cpu` 离线生成。同一份最终权重已在封锁网络的独立 CPU 进程中通过固定验证图的逐 token 核对。其余运行命令见 `code/README.md`。
