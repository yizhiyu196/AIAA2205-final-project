# AIAA2205 图像描述实验

G0 使用冻结的 ImageNet ResNet18 提取 49 个空间位置的视觉特征。生成器用空间注意力和从随机权重训练的 GRU 逐词生成英文描述。词表由 12,000 条训练描述建立，包含 2,087 个正文词和四个特殊标记。验证用 greedy 解码，至少生成一个正文词，最多 30 个，屏蔽 PAD、BOS 和 UNK。课程 MiniLM 只在评分入口离线加载。

## 环境与数据

在项目根目录运行命令。课程数据保存在 `AIAA2205Project/`，训练、验证文件名和原始标签按课程目录结构放置。生成产物写入 `artifacts/`。

```powershell
conda run --no-capture-output -n torch python -m pip install -r code/requirements.txt
conda run -n torch python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.version.cuda, torch.cuda.is_available())"
conda run -n torch python -c "from torchvision.models import ResNet18_Weights; ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)"
```

本次使用 Windows、Python 3.10.18、PyTorch 2.14.1+cu130、torchvision 0.29.1+cu130、RTX 5070 Laptop GPU 8 GiB。若 Windows 证书库报 `[ASN1: NOT_ENOUGH_DATA]`，可使用当前环境的 `certifi` CA 证书重新请求同一官方权重。

```powershell
conda run -n torch python -c "import certifi, ssl, urllib.request as u; from torchvision.models import ResNet18_Weights; ctx=ssl.create_default_context(cafile=certifi.where()); u.install_opener(u.build_opener(u.HTTPSHandler(context=ctx))); ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)"
```

命令中的 `conda` 也可以替换为本机 Conda 的可执行文件。设备默认自动选择，可用 `--device cuda`、`--device cpu` 或 `--device mps` 指定。本次 ResNet18 缓存采用 FP32，CUDA 卷积使用 IEEE FP32。缓存按 split 和指纹存储，并通过排序后的图片 ID 对应特征行。两个 split 的空间缓存合计约 1.46 GB。

## 审计、预提取与小样本验收

```powershell
conda run --no-capture-output -n torch python -u code/train_and_predict.py audit --data-root AIAA2205Project --output artifacts/audit --device cuda
conda run --no-capture-output -n torch python -u code/train_and_predict.py prepare --data-root AIAA2205Project --config code/configs/baseline.yaml --device cuda
conda run --no-capture-output -n torch python -u code/train_and_predict.py check --config code/configs/baseline.yaml --device cuda
conda run --no-capture-output -n torch python -u code/train_and_predict.py overfit --config code/configs/baseline.yaml --device cuda --num-images 32 --steps 500
```

课程示例的 notebook 保存值为 `0.583020`。用当前本地文件和同一 Conda 环境原样运行 notebook 得到 `0.512660`，项目评分器在 CUDA 和 CPU 上得到 `0.512659967`。严格按 `0.583020` 检查会以退出码 1 报告差值 `0.070360033`。以下命令验证评分器与实际重新运行的 notebook 一致。

```powershell
conda run --no-capture-output -n torch python -u code/train_and_predict.py evaluate --data-root AIAA2205Project --split validation --predictions AIAA2205Project/Validation_Predictions_Example.csv --device cuda --expect-score 0.512660 --score-atol 1e-5 --metrics-output artifacts/audit/scorer_recheck.json
```

原样重跑 notebook 代码单元的命令如下。本次 notebook 运行使用 pandas 2.3.3。

```powershell
conda run --no-capture-output -n torch python -u -c "import json; from pathlib import Path; p=Path('AIAA2205Project/Computing_Text_Similarity.ipynb'); cells=json.loads(p.read_text(encoding='utf-8'))['cells']; [exec(compile(''.join(c['source']), f'{p}:cell{i}', 'exec'), globals()) for i,c in enumerate(cells) if c['cell_type']=='code']"
```

## 训练与恢复

`--run-id` 为新实验取唯一名称。实测 run 先跑 60 步并验证中途恢复，再累计训练 3 个 epoch，随后沿用配置设定的 20 轮上限和早停条件。每 50 步保存一次 `last.pt`，每次完整验证后更新 `last.pt`，严格按验证分数更新 `best.pt` 和对应验证 CSV。恢复使用相同配置与有效 batch size。`--max-steps` 和 `--max-epochs` 都是累计上限。正式训练独立初始化可训练权重。

```powershell
conda run --no-capture-output -n torch python -u code/train_and_predict.py train --config code/configs/baseline.yaml --device cuda --run-id G0_seed2205 --max-epochs 3 --max-steps 60
conda run --no-capture-output -n torch python -u code/train_and_predict.py train --config code/configs/baseline.yaml --device cuda --run-id G0_seed2205 --resume --max-epochs 3
conda run --no-capture-output -n torch python -u code/train_and_predict.py train --config code/configs/baseline.yaml --device cuda --run-id G0_seed2205 --resume --max-epochs 20
```

每轮通过训练特征缓存做梯度更新，通过验证特征缓存为全部 2,500 张验证图自由生成。训练 CE 按有效目标 token 加权，完整验证的评分、耗时和生成统计写入 `metrics.jsonl`。`validation_predictions.csv` 对应 `best.pt`，`last.pt` 对应最新可恢复状态。

## 完整验证、导出与离线生成

从图像重新生成并评分时，用 `--checkpoint`。给已有 CSV 独立评分时，用 `--predictions`。直接生成时，用 `predict --images` 指向输入图片目录，也可用 `--split validation` 选择课程验证图片。

```powershell
$g0Run = 'artifacts/runs/G0_seed2205'
conda run --no-capture-output -n torch python -u code/train_and_predict.py export --checkpoint "$g0Run/best.pt" --output "$g0Run/inference.pt"
conda run --no-capture-output -n torch python -u code/train_and_predict.py evaluate --data-root AIAA2205Project --split validation --checkpoint "$g0Run/inference.pt" --device cuda --output "$g0Run/validation_rebuilt.csv" --metrics-output "$g0Run/revalidation.json" --expect-score 0.519223034
conda run --no-capture-output -n torch python -u code/train_and_predict.py verify-export --checkpoint "$g0Run/best.pt" --exported "$g0Run/inference.pt" --data-root AIAA2205Project --output "$g0Run/offline_check.json"
conda run --no-capture-output -n torch python -u code/train_and_predict.py predict --checkpoint "$g0Run/inference.pt" --images path/to/images --device cpu --output predictions.csv
```

离线导出保留完整冻结 backbone、生成器、词表、图像预处理及解码配置。`verify-export` 把导出和固定验证图片复制到临时目录，在封锁网络的独立 CPU 进程中通过 `predict` 生成，逐条核对 token、英文描述及 EOS 状态。

本次正式训练在第 19 轮触发早停，共 3,572 步。最佳 checkpoint 来自第 15 轮，2,500 条自由生成描述的平均余弦相似度为 `0.519223034`。训练循环共 145.85 秒，三次训练命令共 238.69 秒。从导出重新读取原图生成的验证 CSV 与最佳轮的 CSV 字节完全一致。离线导出实测 65,802,247 字节，独立 CPU 进程的 5 张固定图生成 token 全部一致，用时 6.36 秒。详细日志、指标和产物路径见 `artifacts/STATUS.md`。

恢复已有 run 会检查训练源码指纹。上述 G0 恢复命令记录的是第一阶段的实际运行顺序。用当前源码从头复跑 G0 时请为整组命令统一指定新 run ID。当前源码已独立复核第一阶段导出的 G0 checkpoint。

## 第二阶段的 R0、G1 和检索消融

R0 和 G1 复用 `prepare` 生成的两个 IEEE FP32 空间特征缓存。R0 对训练图片的全局向量作 L2 归一化并用余弦 Top-1 取回原始训练描述，仅用于验证对照。G1 用 Top-5 训练描述，逐句运行一层双向 GRU，再用逐 token 文本 attention、图像 attention 和标量门控接入同尺寸的 GRU 解码器。训练时按原图 ID 和 SHA-256 排除同图，每个样本有 20% 概率屏蔽全部候选。验证用同一个训练库，按规范保留原始验证划分。关闭检索复用同一 checkpoint 和 greedy 设置，文本 context 与门控均为零。

下列命令从项目根目录执行。复跑时为 R0 设置新的输出目录，为 G1 设置新的 `--run-id`。实测 G1 先训练 30 步计时并保存，再以相同配置恢复。

```powershell
$r0Run = 'artifacts/runs/R0_resnet18_top1'
$g0Run = 'artifacts/runs/G0_seed2205'
$g1Run = 'artifacts/runs/G1_seed2205'
conda run --no-capture-output -n torch python -u code/train_and_predict.py evaluate --config code/configs/retrieval.yaml --method retrieval-top1 --split validation --device cuda --output "$r0Run/validation_predictions.csv"
conda run --no-capture-output -n torch python -u code/train_and_predict.py evaluate --predictions "$g0Run/validation_predictions.csv" --device cuda --expect-score 0.519223034 --metrics-output artifacts/phase2/g0_regrade.json
conda run --no-capture-output -n torch python -u code/train_and_predict.py check --config code/configs/retrieval.yaml --device cuda --output artifacts/phase2/g1_checks.json
conda run --no-capture-output -n torch python -u code/train_and_predict.py train --config code/configs/retrieval.yaml --device cuda --run-id G1_seed2205 --max-steps 30
conda run --no-capture-output -n torch python -u code/train_and_predict.py train --config code/configs/retrieval.yaml --device cuda --run-id G1_seed2205 --resume --max-epochs 20
conda run --no-capture-output -n torch python -u code/train_and_predict.py evaluate --checkpoint "$g1Run/best.pt" --config code/configs/retrieval.yaml --split validation --cached-features --retrieval-mode off --device cuda --output "$g1Run/validation_retrieval_off.csv" --metrics-output "$g1Run/validation_retrieval_off.json"
conda run --no-capture-output -n torch python -u code/analysis/compare_validation.py --device cuda --r0-run "$r0Run" --g0-run "$g0Run" --g1-run "$g1Run" --output artifacts/phase2
```

R0 的 `validation_predictions_sources.csv` 与 G1 的 `validation_neighbors.csv` 保存检索排名、训练源 ID 和余弦相似度。G1 的 `training_profile.json` 保存计时与显存峰值，`metrics.jsonl` 记录每轮完整验证、训练 CE 与按有效训练目标加权的平均门控值。`artifacts/phase2/comparison.json` 保存四组全量分数和配对分差，同目录的 `fixed_examples.json` 使用 G0 原有的 20 张固定验证图，`per_image_similarity.csv` 提供逐图分数。

G1 第 12 轮的全量验证分数最高，为 `0.526008427`。同一 checkpoint 关闭检索得到 `0.503785670`。G1 累计完成 3,008 步，训练循环 236.52 秒。验证集选型推荐 G1。导出文件内含训练检索库，离线预测只需导出文件和输入图片。

```powershell
conda run --no-capture-output -n torch python -u code/train_and_predict.py export --checkpoint "$g1Run/best.pt" --output "$g1Run/inference.pt"
conda run --no-capture-output -n torch python -u code/train_and_predict.py verify-export --checkpoint "$g1Run/best.pt" --exported "$g1Run/inference.pt" --data-root AIAA2205Project --output "$g1Run/offline_check.json"
conda run --no-capture-output -n torch python -u code/train_and_predict.py evaluate --checkpoint "$g1Run/inference.pt" --split validation --device cuda --expect-score 0.526008427 --output "$g1Run/validation_export_rebuilt.csv" --metrics-output "$g1Run/export_revalidation.json"
```

独立断网 CPU 进程在 5 张固定验证图上的输出 token 全部一致。用导出在 CUDA 上从原始验证图片重建的 2,500 条预测与最佳轮 CSV 字节一致。导出文件为 95,781,231 字节。详见 `artifacts/STATUS.md` 和 `artifacts/phase2/selection.json`。

## 从提交包离线重建测试 CSV

以下命令从解包后的 `Group_...` 目录运行。`$courseRoot` 指向本机课程资料目录，必须含有原始 `Test/`。本次正式推理使用 Python 3.10.18、PyTorch 2.14.1+cu130、torchvision 0.29.1+cu130、CUDA 和 batch size 64。推理从包内 `model/final_model.pt` 读取 ResNet-18、生成权重和检索库。指定设备为 `cpu` 也可以离线生成，复核原提交 CSV 的 SHA-256 时请沿用本次实测设备和版本。

```powershell
$courseRoot = 'C:\path\to\AIAA2205Project'
$modelSha = '96873caf2be58d70a87e6701f070839e8e499a6dde2a97ee3ea9d4379bd5fb6d'
conda run -n torch python -m pip install -r code/requirements.txt
conda run --no-capture-output -n torch python -u code/train_and_predict.py predict --checkpoint model/final_model.pt --split test --data-root "$courseRoot" --device cuda --batch-size 64 --expect-checkpoint-sha256 $modelSha --output test_predictions_rebuilt.csv --metrics-output test_inference_rebuilt.json
conda run --no-capture-output -n torch python -u code/train_and_predict.py validate-predictions --data-root "$courseRoot" --predictions test_predictions_rebuilt.csv
Get-FileHash -Algorithm SHA256 test_predictions.csv, test_predictions_rebuilt.csv
```

原提交 CSV 的 SHA-256 为 `8848ffd9b88f5f712a7fc900f80892014ff8cc4e8380d92a642bbff7f60826bb`。验收命令按原始测试图片文件名 stem 核对完整的 2,625 个 ID，执行严格 UTF-8 读入并检查 `image_id,description` 列顺序、空描述及重复 ID。

## 本地报告更新与打包

在项目根目录，英文报告源文件位于 `artifacts/delivery/report_src/`。填入 `authors.tex` 中的注册组员全名和学号，并在 `contribution.tex` 填写每位组员的实际贡献。在报告源目录用 Tectonic 运行 `tectonic --color never --keep-logs main.tex`。渲染核对主文恰好四页、贡献声明紧随其后，再将生成的 `main.pdf` 复制为项目根目录的 `report.pdf`。

返回项目根目录后，将 `$groupId` 换为 Canvas 数字组号。打包命令用该组号生成 ZIP 名称及唯一顶层目录，验收命令解压并检查白名单、模型大小和哈希、CSV 和报告。占位版使用 `PENDING_CANVAS_ID`。

```powershell
$groupId = 'PENDING_CANVAS_ID'
$modelSha = '96873caf2be58d70a87e6701f070839e8e499a6dde2a97ee3ea9d4379bd5fb6d'
conda run --no-capture-output -n torch python -u code/train_and_predict.py package-submission --group-id $groupId
conda run --no-capture-output -n torch python -u code/train_and_predict.py validate-submission --group-id $groupId --data-root AIAA2205Project --expect-checkpoint-sha256 $modelSha --metrics-output artifacts/delivery/package_validation.json
```
