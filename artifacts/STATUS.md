# AIAA2205 实验进展

日期为 2026-12-03（Asia/Shanghai）。以下先记录第一阶段 G0，再记录第二阶段 R0、G1 和验证集选型。课程 README 标注 Preview Version，截止时间显示为 2026-12-09 23:59，时区和正式发布时间以 Canvas 公告为准。

## 数据与环境审计

- 课程训练和验证数据审计完成。12,000 张训练图和 2,500 张验证图全部可解码，图片与标签一一对应。训练集内有 3 组同字节图片，跨训练和验证有 3 组。完整明细见 `audit/audit.json` 和 `audit/duplicates.json`。
- Conda `torch` 环境的 RTX 5070 Laptop GPU 已通过 CUDA 实测。冻结 ResNet18 使用 `IMAGENET1K_V1`，原始权重 SHA-256 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。IEEE FP32 缓存用时约 33.2 秒（训练）和 7.0 秒（验证）。

## 正确性检查

冻结参数与 BatchNorm、训练目标右移、PAD 屏蔽、因果性、验证目标隔离、缓存一致性及 checkpoint 重载检查通过。不同 batch shape 下，缓存与在线空间特征的最大绝对差为 `0.00011015`，归一化全局向量为 `0.000000548`。详见 `audit/g0_checks.json` 和 `audit/cache_precision.log`。

## 课程示例评分回归

当前示例 CSV 在原样运行的 notebook 上得到 `0.512660`，在项目评分器的 CUDA 和 CPU 上均得到 `0.512659967`。与 notebook 保存输出的 `0.583020` 差 `0.070360033`，严格回归失败。原始课程文件保持只读。证据见 `audit/notebook_cuda.log`、`audit/scorer_saved_score_comparison.json` 和 `audit/scorer_notebook_reexecution_comparison.json`。

## 32 图过拟合检查

固定 seed 2205，500 步 CE 从 `7.753810` 降至 `0.002395`，自由生成与分词后的标签逐词匹配 32/32。总耗时 26.66 秒。`train_00394` 生成 “a brown and white dog is standing next to a green hose”。完整学习曲线与各阶段样例见 `audit/g0_overfit.json`。

## 正式训练与完整验证

`G0_seed2205` 使用 seed 2205、batch size 64、AdamW 学习率 `3e-4`、weight decay `1e-4`、dropout 0.2 和梯度裁剪 1.0。第 60 步保存后验证了中途恢复。初始预算为 3 轮，随后根据每轮实测吞吐和验证分数，经一次同配置恢复延长至配置的 20 轮上限。实际在第 19 轮触发早停，完成 3,572 步。前三十个 batch 实测约 1,172 图/秒。训练循环合计 145.85 秒，19 次完整验证的自由生成与评分合计分别为 14.92 秒和 7.12 秒，三次训练命令墙钟时间合计 238.69 秒。本轮正式训练预算为 15 分钟，后续独立验证及导出验收另计。

| 指标 | 结果 |
| --- | ---: |
| 最佳轮、对应全局步 | 15、2,820 |
| 全量验证平均余弦相似度 | 0.519223034 |
| 最后一轮验证分数 | 0.511455774 |
| 最佳轮平均正文词数 | 11.18 |
| 最佳轮不同描述 | 2,163 / 2,500 |
| 最佳轮自然 EOS | 99.96% |
| 最佳轮含重复三元短语 | 5.64% |

每轮实验数据在 `runs/G0_seed2205/metrics.jsonl`，汇总在 `summary.json`，20 张固定验证图的预测与参考描述在 `qualitative_examples.json`。`best.pt` 为 107,744,135 字节，`last.pt` 为 107,745,159 字节。

## 独立全量复验与 CPU 离线重载

`runs/G0_seed2205/inference.pt` 为 65,802,247 字节，模型总参数为 16,415,851，可训练参数为 5,239,339。导出文件 SHA-256 为 `9c69785ba83476711882a2dfb92b4e65a70362dee805ea3372d2f9577a14a704`。

从导出模型与原始验证图片重建了 2,500 条描述，CSV 与 `validation_predictions.csv` 的字节一致，SHA-256 为 `335569cf38fa6326266c340708478eca15d62042cbb65e9dfb55d5f8aa70cdf6`。独立复验分数为 `0.519223034`，从原始图片重建约 16.77 秒，含评价模型加载的评分约 4.68 秒，详见 `revalidation.json`。另在封锁网络、使用空 Torch 权重缓存、换了工作目录的独立 CPU 进程中对 5 张固定验证图运行推理，导出前后 token、英文描述及 EOS 状态逐条一致，总耗时 6.36 秒，详见 `offline_check.json`。

## 复跑命令

完整流程见 `code/README.md`。正式运行的恢复、导出与 CPU 离线验收命令如下。

```powershell
$g0Run = 'artifacts/runs/G0_seed2205'
conda run --no-capture-output -n torch python -u code/train_and_predict.py train --config code/configs/baseline.yaml --device cuda --run-id G0_seed2205 --resume --max-epochs 20
conda run --no-capture-output -n torch python -u code/train_and_predict.py export --checkpoint "$g0Run/best.pt" --output "$g0Run/inference.pt"
conda run --no-capture-output -n torch python -u code/train_and_predict.py verify-export --checkpoint "$g0Run/best.pt" --exported "$g0Run/inference.pt" --data-root AIAA2205Project --output "$g0Run/offline_check.json"
```

## 第二阶段进度与预算

`R0_resnet18_top1` 和 `G1_seed2205` 是独立运行目录，复用 G0 的训练和验证图像空间特征缓存。当前课程 notebook 重跑仍为 `0.512659967`，保存值 `0.583020` 与重跑差 `0.070360033`。本轮以重跑输出 `0.512660` 作评分器回归并通过 `1e-5` 容差。对 G0 的原始预测 CSV 复核为 `0.519223034`。日志见 `phase2/notebook.log`、`phase2/scorer_regression.json` 和 `phase2/g0_regrade.json`。

R0 全量验证分数 `0.436680377`。G1 长训练前的检查覆盖了异 ID 同图排除、并列与不足候选、全屏蔽及零 context 和门控、变长候选独立打包、有限的前向与反向、文本分支非零梯度及 checkpoint 重载。`phase2/g1_checks.json` 保留检查和实测梯度范数。

G1 前 30 个 batch 在 RTX 5070 Laptop GPU 上耗时 2.56 秒，约 749 图/秒，峰值分配 952,243,200 字节，峰值缓存分配器保留 1,071,644,672 字节。估计每轮训练约 16 秒，因此沿用 batch size 64、逐 token attention、seed 2205 和 G0 的预处理、词表、解码及 AdamW 设置。正式训练预算 15 分钟，设置上限 20 轮及 4 轮早停。已保存第 30 步，并从该步恢复正式运行。

### 四组完整验证

| 方法 | 2,500 张平均余弦相似度 | 去除 3 张跨集同图后的 2,497 张 |
| --- | ---: | ---: |
| R0 Top-1 原始训练描述 | 0.436680377 | 0.436003566 |
| G0 无检索生成 | 0.519223034 | 0.519268155 |
| G1 开启检索 | 0.526008427 | 0.525932729 |
| 同一 G1 关闭检索 | 0.503785670 | 0.503852308 |

G1 开启检索比 G0 高 `0.006785`，比同权重关闭检索高 `0.022223`。去除跨集同字节图片后，两项差值为 `0.006665` 和 `0.022080`。按验证图片配对重抽样 2,000 次，两个差值的 95% 区间分别为 `[0.000189, 0.012908]` 和 `[0.016415, 0.028564]`。区间描述本验证集的配对波动。G1 的最佳轮同样由该验证集选出，本轮只有 seed 2205 的训练结果。

G1 实际执行 16 轮、3,008 步，在连续 4 次未达到显著改善后早停。最佳第 12 轮对应全局步 2,256，最后一轮分数 `0.524264336`。训练循环累计 236.52 秒，所有轮次的验证生成和评分分别累计 19.82 秒和 5.82 秒。两次训练命令墙钟时间合计 314.73 秒，其中第 30 步保存命令 22.49 秒，恢复命令 292.24 秒。R0 端到端 15.59 秒，其中空间特征池化与检索 1.78 秒。G0 的 checkpoint、验证 CSV 和原有指标文件经 SHA-256 核对保持一致，并用当前代码通过独立离线复验。

### 固定验证样例

`phase2/fixed_examples.json` 记录同一组 20 张图片的四组预测、参考句和 Top-5 训练源。启动检索后，2,500 条描述中有 1,666 条发生变化，55 条与 R0 的 Top-1 训练描述分词后完全一致。

| 图片 | G1 关闭检索的描述 | G1 开启检索的描述 | 观察 |
| --- | --- | --- | --- |
| `validation_00316` | a woman is standing in front of a white van | a woman is standing in front of a white bus | 五条候选均提到公交车。开启后辨对车辆类型，图中两名行人的行走动作和数量仍有遗漏。 |
| `validation_01950` | a man in a blue shirt is reading a book | a man and a woman are sitting on a couch reading a book | 开启后写出两名主要人物，也引入了女性和沙发。第 2 条候选含有这两个细节，画面中的两名男子正在弹钢琴。 |
| `validation_02052` | a man in a white hat is playing with a white dog | a man is playing with a dog in a barn | 关闭时识别了白狗。开启后丢失颜色，并把商店前的街道写成谷仓。两组都将遛狗写成玩耍。 |
| `validation_02320` | a white and red airplane is on a runway | a white and red airplane is flying through the air | 开启后写出飞机已经离地，动作仍缺少跑道起飞这个细节。Top-1 的原始句保留了起飞和跑道。 |

### 选型与离线验收

验证集选型推荐 `G1_seed2205` 第 12 轮。全量得分最高，去除三张同图后仍保持领先，同一 checkpoint 的消融也显示检索带来增益。相对 G0 的优势较小，且在固定样例中仍有颜色、动作和场景误差。G1 参数为 16,910,444 个，其中可训练 5,733,932 个。两种生成模型共享种子与主要训练设置，额外的文本模块和实际早停轮数不同。

`runs/G1_seed2205/inference.pt` 实测 95,781,231 字节，包含冻结 ResNet18、生成器和 12,000 张训练图的检索库。训练库指纹为 `8f55fc9aac5fc4e9be3d76b079bc4b91174c8c5ffd15e237576a5134616ce0b1`。独立 CPU 子进程在封锁网络、使用空 Torch 缓存的临时目录中，对同一批固定验证图片生成 5/5 一致的 token、描述及 EOS 状态，总耗时 5.72 秒。用导出文件从原始验证图片重新生成全部 2,500 条描述，重建 CSV 与最佳轮 CSV 字节一致，独立得分为 `0.526008427`。报告位于 `runs/G1_seed2205/offline_check.json` 和 `export_revalidation.json`。

| checkpoint | 实际字节数 | SHA-256 |
| --- | ---: | --- |
| `runs/G0_seed2205/best.pt` | 107,744,135 | `d41b21f40482ff8b7b0d7c0fe11a87cf61a20fd197fbba9b4a44b1a4c1c3e99e` |
| `runs/G1_seed2205/best.pt` | 141,691,475 | `471b315f2c1c9e9b7dfb074f6bc4f7b8a3167e90907a523c519711b71c022e3f` |
| `runs/G1_seed2205/last.pt` | 141,692,563 | `f0d6fbe7d4baf9e2c59aca80cd249547d2182b6cdfd8af99823b0091f37085d9` |
| `runs/G1_seed2205/inference.pt` | 95,781,231 | `96873caf2be58d70a87e6701f070839e8e499a6dde2a97ee3ea9d4379bd5fb6d` |

完整权重清单见 `phase2/checkpoints.json`，验证集推荐见 `phase2/selection.json`，四组评分、同图敏感性分析和逐图分差见 `phase2/comparison.json`。训练跑法、消融、比较和导出命令见 `code/README.md`。

## 最终交付与验收

2026-12-03 18:35（Asia/Shanghai）锁定 `G1_seed2205` 第 12 轮（第 2,256 步）。Canvas 正式要求由用户确认为与本地课程 README 一致。根据用户安排，本次 ZIP 的组号、报告作者和学号使用占位，贡献声明正文留空。

| 产物 | 路径 | 实测验收 |
| --- | --- | --- |
| 锁定记录 | `artifacts/final_selection.json` | 2,500 张验证图得分 `0.526008427`，记录检索库指纹、预处理和解码配置 |
| 最终权重 | `model/final_model.pt` | 95,781,231 字节，源文件、最终文件及 ZIP 内权重的 SHA-256 一致，严格小于 200,000,000 字节 |
| 测试 CSV | `test_predictions.csv` | UTF-8，列名及顺序为 `image_id,description`，覆盖 2,625 个测试 stem，缺失、额外、重复和空描述均为 0 |
| 英文报告 | `report.pdf` | CVPR 2027 camera-ready，Letter 双栏，4 页主文，第 5 页为贡献声明及参考文献。已逐页渲染检查 |
| 本地占位 ZIP | `submission/Group_PENDING_CANVAS_ID.zip` | 85,469,372 字节，唯一顶层目录 `Group_PENDING_CANVAS_ID/`，23 个白名单文件，干净解包验收通过 |

权重 SHA-256 为 `96873caf2be58d70a87e6701f070839e8e499a6dde2a97ee3ea9d4379bd5fb6d`。
测试 CSV SHA-256 为 `8848ffd9b88f5f712a7fc900f80892014ff8cc4e8380d92a642bbff7f60826bb`。
英文报告 SHA-256 为 `d96aa5b53187b2d3090765516b50d709bb5361865a51aabfe8d8b2fe27515bbe`。
ZIP SHA-256 为 `9e2ab912515725203d702e68010463d9abd8e7243ed98cc584f146ddd9eb2dbd`。

### 测试推理与独立验收

正式推理前，从 `model/final_model.pt` 在封锁网络的独立 CPU 进程运行固定五张验证图，逐一匹配第二阶段的 token、英文描述和 EOS 状态。之后使用 RTX 5070 Laptop GPU、CUDA、batch size 64 和锁定的 greedy 配置运行测试推理。生成耗时 32.84 秒，含 CSV 写入和复核共 33.44 秒。命令、设备、耗时和哈希见 `artifacts/delivery/test_inference.json`，独立 CSV 验收见 `artifacts/delivery/test_csv_validation.json`。

```powershell
$modelSha = '96873caf2be58d70a87e6701f070839e8e499a6dde2a97ee3ea9d4379bd5fb6d'
conda run --no-capture-output -n torch python -u code/train_and_predict.py predict --checkpoint model/final_model.pt --split test --data-root AIAA2205Project --device cuda --batch-size 64 --expect-checkpoint-sha256 $modelSha --output test_predictions.csv --metrics-output artifacts/delivery/test_inference.json
conda run --no-capture-output -n torch python -u code/train_and_predict.py validate-predictions --data-root AIAA2205Project --predictions test_predictions.csv
```

英文版 ZIP 解压到 `artifacts/delivery/unpacked_en/Group_PENDING_CANVAS_ID/` 后，复检了结构、未压缩权重、CSV 及报告页序。通过逐文件 SHA-256 比较，英文版更新了报告及其编译说明，其余 21 个文件与先前验收的 ZIP 字节一致。先前用相同代码和权重在断网进程中重建了 2,625 条测试描述，所得 CSV 与交付 CSV 字节一致，重建用时 16.53 秒。证据见 `artifacts/delivery/package_validation.json`、`artifacts/delivery/english_release_validation.json`、`artifacts/delivery/packaged_replay_validation.json` 和 `artifacts/delivery/report_validation.json`。

### 正式提交前待补齐

在 `artifacts/delivery/report_src/authors.tex` 填写 Canvas 注册组员全名和学号，在 `contribution.tex` 填写每位组员的实际贡献。根据 `code/README.md` 重新编译并渲染验收，用真实数字组号生成与顶层目录同名的 ZIP，复检后由组员在 Canvas 提交。
