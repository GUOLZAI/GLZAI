# 果篮子

**研究实验室 · Research Lab**

一套可以完整跑通的实验代码：分类、图像、序列预测、遗传优化和强化学习，放在同一个入口里。
结果会写成日志、指标和一张总览图，方便核对每一次运行。

![实验总览](docs/report.png)

## 这里有什么

| 模块 | 作用 |
| --- | --- |
| MLP | 表格分类，带批归一化、Dropout 和小批量训练 |
| CNN | 结构化图像分类 |
| LSTM / Transformer | 同一段序列上的下一步预测，便于对照 |
| 遗传算法 | 带精英保留的组合优化 |
| DQN | 经验回放驱动的平衡决策 |
| 随机森林 | 手写数字上的传统模型基线 |

## 结构

```text
src/guolanzi/
  data.py      数据生成与数字集
  models.py    MLP、CNN、LSTM、Transformer、DQN
  train.py     分类与序列训练
  evolve.py    遗传优化
  rl.py        回放池与决策训练
  viz.py       实验总览图
  __main__.py  一次跑完全部实验
docs/
  report.png   总览图
  summary.json 指标
```

## 运行

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m guolanzi
```

输出在 `artifacts/`：

- `run.log` 运行记录
- `summary.json` 指标
- `report.png` 总览图
- `mlp.pt` 分类模型

## 一次运行

以下数字来自默认设置：随机种子 42，CPU，MLP 训练 8 轮。换机器或轮数后，数值会变。

| 指标 | 结果 |
| --- | --- |
| MLP 分类准确率 | 0.8310 |
| CNN 图像准确率 | 1.0000 |
| LSTM 序列均方误差 | 0.0278 |
| Transformer 序列均方误差 | 0.0281 |
| 遗传算法最佳适应度 | 87.00 |
| DQN 最近 10 轮平均回报 | 24.50 |
| 随机森林数字识别准确率 | 0.9648 |

CNN 使用的是带有类别条带的结构化样本，用来确认卷积网络能够学会这个模式，不代表真实图像基准。

## 说明

实验数据由程序生成，或来自公开的手写数字集。这里只展示方法和可复现的运行结果，不构成投资建议。
