# dm1600：第 2460 轮 checkpoint 与完整现存训练结果

2026-12-17 按用户要求停止训练。**权重保存到第 2460 轮，完整逐轮准确率与训练 loss 记录到第 2463 轮**；第 2461–2463 轮没有新的测试评估。原定目标为 2800 轮，未继续训练。

[下载 checkpoint（模型 + AdamW 状态）](https://github.com/qt336/multi-reasoning/releases/download/dm1600-len31-hold-epoch2460/dm1600-epoch-002460.pt) · [下载全部现存日志、代码与诊断结果](https://github.com/qt336/multi-reasoning/releases/download/dm1600-len31-hold-epoch2460/dm1600-results-through-2463.tar.gz) · [Release](https://github.com/qt336/multi-reasoning/releases/tag/dm1600-len31-hold-epoch2460)

| 指标 | 第 2460 轮 |
|---|---:|
| 固定 1 万条训练样本准确率 | 99.78%（9978/10000） |
| Canonical 测试准确率 | 89.66%（8966/10000） |
| Noncanonical 测试准确率 | 29.59%（2959/10000） |
| 整体测试：Canonical × 1/3 + Noncanonical × 2/3 | 49.6133% |
| 训练交叉熵 | 0.00494640745 |
| 学习率 | 0.00005079334700599354 |

截至停止时，Canonical 最高为 **93.93%（第 2410 轮）**。最后完成的第 2463 轮训练样本准确率为 99.78%，训练 loss 为 0.00536459736。这里的训练准确率来自固定抽样的 1 万条，并非遍历 650 万条后的全量准确率。

## 全程准确率与 loss

![全程准确率，整体测试按 1:2 加权](accuracy_natural.png)

![全程训练 loss](train_loss.png)

![已实际记录的 Canonical 与 Noncanonical 测试 loss](test_loss/test_loss.png)

[原始逐轮 CSV](accuracy.csv) 共 **2464 行（epoch 0–2463）**，含 **493 次测试（epoch 0、5、…、2460）**。[加权 CSV](accuracy_reweighted.csv) 的 `test_accuracy_natural_weighted` 为图中整体测试准确率。原始 `test_accuracy` 保留配对测试集 1:1 合并结果（第 2460 轮为 59.625%），不能将它当作 1:2 加权指标。

**测试 loss 的连续记录仅覆盖第 1755–2200 轮，共 90 次；2200 轮之后没有保存 Can/Noncan 测试 loss，本次没有补算或插值。** [测试 loss CSV](test_loss/test_loss.csv) 保留每次评估的样本数、checkpoint 哈希和时间；更早的已存记录见原始归档与本仓库历史结果。注意力诊断也保留各自实际 epoch，未冒充第 2460 轮的热图。

## 配置与学习率

3 层单头因果 Transformer；序列长度 31（15 对事实 + 查询），4 步推理，`dm=1600`、`dff=3200`、词表大小 101。固定训练集 6,500,000 条，数据 seed 2027、训练 seed 2031；全局 batch 4000，最后阶段使用 4 张 GPU，FP32、关闭 TF32，AdamW 的 weight decay 为 0.15。Can/Noncan 各 10,000 条，共享同一事实、查询与答案，以事实顺序区分。

前 20 轮 warmup 到 `1e-4`，随后使用原定 2000 轮周期的 cosine；从第 1001 轮起固定为第 1000 轮末的 **5.079334700599354e-5**。后续延长至 2200、2400、2800 轮没有重新缩放 cosine 周期。[最终配置](config.json) · [学习率变更记录](lr_schedule_change.json) · [停止状态](status.json)

## 文件与校验

- [summary.json](summary.json)：归档范围、最新指标及 checkpoint 信息。
- [logs/index.json](logs/index.json)：所有现存训练/诊断日志的原路径及哈希；各日志用 gzip 无损压缩，含初始训练和历次续训日志。
- [source_at_launch/](source_at_launch/) 与 [最后阶段训练程序](restarts/extend2800_20261215_1200/train_extend2800.py)：数据生成、模型、评估与实际续训源代码。完整历史启动/迁移脚本在 Release 结果包中；它们保留原训练机路径，换机器时需调整路径。
- [固定训练评估样本索引](train_accuracy_sample_ids.npy)、[数据配置](data/dataset.json)、[数据 SHA-256](dataset.sha256)：保留评估抽样与数据校验信息。650 万条训练数组不重复放入结果包，可用归档代码和配置生成。
- [archive_manifest.json](archive_manifest.json)：Release 结果包内各文件的大小和 SHA-256。原始 CSV/log 保留历史直接合并测试口径；当前主图始终使用 1:2 加权。

Checkpoint 为原始 PyTorch 文件，**742,193,978 字节**，含 28 项 AdamW 参数状态，优化步数 **3,997,500**。SHA-256：

```text
f7a34b0fcdb7e4780a4d391d7222028b06fc9dddd2658b33ef911eb98f0a6a1f  dm1600-epoch-002460.pt
```

第 2463 轮仅有结果记录，不存在对应权重。历史第 1485 轮及早期 checkpoint 链接仍保留。本次归档未重新执行或改写历史注意力消融实验。
