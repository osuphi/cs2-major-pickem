# CS2 Major Pick’Em

用赛前对阵胜率模拟 16 队瑞士轮，按命中至少五格的概率选卡。支持混合 BO1 / BO3、全程 BO3，以及单独的八队淘汰赛。

**[使用手册](docs/GUIDE.md) · [回测结果与局限](docs/RESULTS.md) · [新加坡复盘](docs/REVIEW.md) · [预测上限](docs/CEILING.md) · [许可证](LICENSE)**

瑞士轮有三个互斥的栏位。全胜选 2 队，普通晋级选 6 队，全败选 2 队。普通晋级只计 3–1 和 3–2。把实际 3–0 的队伍填在普通晋级栏，这一格不得分。

| 要做什么 | 程序 | 说明 |
|---|---|---|
| 用历史比赛估计每对队伍的胜率 | [train.py](src/pickem/models/train.py) | [时间切分和输入格式](docs/GUIDE.md#赛前训练) |
| 已有对阵胜率，直接选卡 | [optimize.py](src/pickem/optimization/optimize.py) | [单模型](docs/GUIDE.md#赛前选卡) · [多模型联合选择](docs/GUIDE.md#多模型共同选择整张作业) |
| 比较固定卡，检查首选是否稳定 | [card_stability.py](src/pickem/evaluation/card_stability.py) | [查看独立复核结果](docs/GUIDE.md#复核首选卡) |
| 锁卡前保存预测，赛后原样评分 | [prospective.py](src/pickem/evaluation/prospective.py) | [归档与核验](docs/GUIDE.md#保五敏感度与赛前留档) |
| 赛中更新过关概率，赛后复盘 | [exact_swiss.py](src/pickem/swiss/exact_swiss.py) · [swiss_replay.py](src/pickem/evaluation/swiss_replay.py) | [瑞士轮算分](docs/GUIDE.md#赛中算分) |
| 预测八队淘汰赛 | [bracket.py](src/pickem/playoffs/bracket.py) | [淘汰赛目标和输入](docs/GUIDE.md#八队淘汰赛) |

## 快速试用

使用 Python 3.10 或更高版本。在项目根目录执行下面的命令。只运行这个例子需要 NumPy。

```sh
python -m pip install .
python -m pickem --help
```

将下面的 Python 代码保存为 `example.py`，运行 `python example.py`。示例用 16 个虚构队名和按种子差构造的胜率，直接打印第一张卡和它在另一批模拟里的通过率。

```python
from pickem.optimization.optimize import search

teams = list("ABCDEFGHIJKLMNOP")
matrix = [[0.5 + (j - i) / 40 for j in range(16)] for i in range(16)]
forecast = {
    "seeds": teams,
    "all_bo3": True,
    "models": [{"weight": 1, "bo3": matrix}],
}
best = search(forecast, None, count=2000, seed=42, top=1)["finalists"][0]
print(best["card"])
print(f'{best["held_out_pass_rate"]:.1%}')
```

替换成实际输入时，每个矩阵的行和列都按官方种子顺序排列。第 i 行第 j 列是 i 队取胜的概率，反向两格之和须为 1。混合赛制还需要 `bo1` 矩阵。

## 用自己的数据

训练、模型对照和完整测试需要安装其余依赖。仓库不附带比赛数据库、选手统计、第三方图片或个人作业。

```sh
python -m pip install -e ".[full]"
python -m unittest discover -s tests -t . -p "test_*.py"
```

已有三份同一阶段的预测时，可直接联合选卡。三份文件要使用相同的日期、种子顺序和赛制。

```sh
python -m pickem optimize standard.json --joint-model elite.json --joint-model player.json --criterion regret --draws 100000 --seed 42 --top 1
```

读取 `finalists[0].card` 得到首选，`held_out_by_model` 给出各模型对这张卡的独立模拟估计。模型共享部分输入和训练数据，模拟比例只在这些假设下成立。

## 项目结构

| 目录 | 内容 |
|---|---|
| [src/pickem/models](src/pickem/models) | 历史特征、实力估计和训练 |
| [src/pickem/swiss](src/pickem/swiss) | 瑞士轮配对、模拟及精确算分 |
| [src/pickem/optimization](src/pickem/optimization) | 首卡搜索、全胜位置与 C++ 枚举 |
| [src/pickem/playoffs](src/pickem/playoffs) | 淘汰赛预测和签表选择 |
| [src/pickem/evaluation](src/pickem/evaluation) | 留档、回放、换卡比较和稳定性检查 |
| [experiments](experiments/pickem_experiments) | 独立的研究模块，默认预测不会加载 |
| [tests](tests) · [docs](docs) | 自动测试、操作手册和研究记录 |

从旧版升级时，请重新安装项目。原来的 `python optimize.py` 改为 `python -m pickem optimize`，原来的 `python swiss_replay.py` 改为 `python -m pickem swiss-replay`。子命令沿用原脚本名并把下划线改为连字符，参数和数据格式保持不变。[查看安装与导入方式](docs/GUIDE.md#安装与升级)

## 目前的结论

**保留三模型联合选卡，研究暂停至下一届 Major。** 六届 16 个阶段的历史主回放通过 8 关。加入赛前公开作业曾多过 1 关，增益集中在同一届。[跨阶段表现、落选队风险和连续两站状态](docs/REVIEW.md)均未带来净增。

[预测上限模拟](docs/CEILING.md)显示，假定现有对阵概率正确，枚举选卡只将模拟过关率从 28.11% 提至 28.23%。真实赛事的预测上限仍未知。下届优先[在锁卡前归档唯一首选](docs/GUIDE.md#保五敏感度与赛前留档)，赛后按原卡评分。

## 许可证与来源

本项目的全部源码和文档采用 MIT 许可证。项目版权署名为 osuphi，许可文件同时保留了窗口 Elo 参考项目的原始版权声明。[查看完整许可证](LICENSE)

瑞士轮配对依据 Valve 的 Major 补充规则。窗口 Elo 参考 holygodly 的实现。[Valve 规则](https://github.com/ValveSoftware/counter-strike_rules_and_regs/blob/main/major-supplemental-rulebook.md) · [Elo 参考实现](https://github.com/holygodly/CS2-Major-ELO-PickEm-Predictor) · [ML 参考项目](https://github.com/holygodly/CS2-Major-ML-PickEm-Predictor)
