# acem · Python learning labs

Two small, independent experiments with synthetic inputs. Run from the repository root using Python 3.10+ with the standard library. No model, dataset, robot or network connection is required.

## [GripGuard](gripguard/) · 夹持监测模拟

```sh
python gripguard/demo.py
python -m unittest discover -s gripguard
```

Four simulated channels report force and travel every 20 ms. Stable contact changes CLOSING to HOLDING at 0.06 s. Sustained slip causes a latched FAULT at 0.14 s. Try setting slip_mm to zero to compare the trace. This is a teaching simulation. Its example thresholds are unvalidated for physical equipment.

观察四路传感器从稳定接触到持续滑移的状态变化。将滑移量改为零，比较两次输出。该示例仅用于仿真教学。

## [Retrieval metrics](retrieval/) · 多视角检索

```sh
python retrieval/first_steps.py
python -m unittest discover -s retrieval
```

A query ranks three synthetic candidates by cosine similarity. Front-view scores put B first. Averaging both views moves A to first place. The example also calculates Rank-k, MRR and average precision and checks for identity leakage across dataset splits.

单视角排序为 B、A、C，双视角平均得分排序为 A、B、C。观察第二个视角如何改变排名。示例使用手工构造的向量，不能据此推断真实模型性能。

Each lab has its own MIT license covering its source and tests. Existing files outside these directories retain their original terms.
