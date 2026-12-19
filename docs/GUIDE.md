# 使用手册

[项目首页](../README.md) · [回测结果与局限](RESULTS.md)

## 安装与升级

使用 Python 3.10 或更高版本。在项目根目录安装到当前虚拟环境。已有对阵胜率时，基础选卡和算分仅需要 NumPy。

```sh
python -m pip install .
python -m pickem --help
python -m pickem optimize --help
```

训练、部分研究命令和完整测试使用额外依赖。开发时可使用可编辑安装。

```sh
python -m pip install -e ".[full]"
python -m unittest discover -s tests -t .
```

安装后可在任意目录调用 `python -m pickem`，也可以直接输入 `pickem`。文件参数相对于执行命令时的目录解析。下文编译 C++ 和运行测试的示例从项目根目录执行。

旧版的脚本名去掉 `.py` 并将下划线替换为连字符即可作为子命令。原来的 Python 顶层导入需要改成包路径。下例只展示导入方式，研究模块需安装完整依赖。

```python
from pickem.optimization.optimize import search
from pickem.swiss.exact_swiss import evaluate
from pickem.playoffs.bracket import recommend
from pickem.evaluation import card_comparison
from pickem.models import temporal_features
from pickem_experiments import independent_ratings, seed_effect
```

## 赛前训练

```sh
python -m pickem train --history matches.jsonl --stage stage.json --lineups ranks.json --output forecast.json
```

- `matches.jsonl` 每行一场已结束的系列赛。必填字段为 `id`（唯一标识）、`date`（YYYY-MM-DD）、`first` 和 `second`（统一的队名）、`best_of`（1、3 或 5）、`won`（第一队赢填 1，输填 0）。可选的 `maps` 形如 `[["ancient",1],["mirage",0]]`，方向同样以第一队为准。每场比赛只提供一次。
- `stage.json` 必填 `date` 和 `seeds`，种子按官方顺序列出 16 队。用 `all_bo3: true` 指定全程 BO3。可用 `map_pool` 指定赛季地图池。可选的 `rosters` 是包含 `team`、`published`、`players` 的记录列表，只接受开赛日前公布的五人名单。
- 可省略 `--lineups`。如提供，排名文件是按发布日期递增的快照数组，每条含 `published`、`as_of` 和 `teams`。每支队的格式为 `[队名, 名次, 积分, 五名选手的名称列表]`。数据不足时阵容模型退回基础组合。
- 可用 `--confirmed earlier.jsonl` 传入已经结束的上一阶段比赛，格式同历史文件，供当前阶段状态更新。模型按日期切分训练、调参和校准窗口，需在开赛前 60 天以前、前 60 至 30 天、前 30 天至前两天都提供足够历史。可用 `--train-from YYYY-MM-DD` 限定训练起点。

基础组合使用 Elo、逻辑回归、XGBoost 和 MLP。另两组预测分别加入排名积分，以及根据阵容变动校准的神经网络组合。默认按 50% 排名组合、25% 基础组合、25% 自适应组合生成整届赛事。实验对照可以用 `--window-elo later` 或 `opening` 单独输出窗口 Elo 与排名模型的混合预测。

### 排名与动态实力

比赛数据和种子表应使用同一套队名。可在阶段文件中用 `"ranking_aliases": {"Full Team A": "A"}` 把排名表里的队名映射到比赛用名。程序逐期检查同一张排名表中的不同名称是否被合并，如有冲突便停止并提示日期和队名。若原表同一名字下本来就有多套阵容，沿用原有处理，跳过该队当期排名。队名统一前要保留原始记录，已经被覆盖的排名无法从处理后的文件中恢复。

```sh
python -m pickem train --history matches.jsonl --stage stage.json --lineups ranks.json --confirmed earlier.jsonl --strength dynamic --output dynamic.json
python -m pickem train --history matches.jsonl --stage stage.json --lineups ranks.json --confirmed earlier.jsonl --strength blend --output blend.json
```

默认 `--strength standard` 沿用原组合。`dynamic` 用按天更新的实力和不确定度估计对阵胜率，近期表现按对手强度调整，并加入分图、排名和阵容延续性特征。久未比赛会降低旧成绩的影响。正则化逻辑回归使用过去两年内的历史对局校准这些特征，至少需要 100 场可用比赛。`blend` 在每次模拟开始时以各一半的概率选择原组合或动态模型，并在整次模拟中沿用。动态模式属于实验选项，不能同时指定 `--window-elo`。

回测同届多个阶段时，可设置 `training_cutoff` 为该届首阶段日期，冻结参数拟合窗口，仍按各阶段的 `date` 更新赛前特征。不设置时按当前阶段日期训练。普通历史会隔开开赛前一天，已确认完赛的前一阶段可用 `--confirmed` 补入。动态模型按日期和双方队名去重，同一对队伍同日多次交手时不能靠这个字段区分，请勿作为同日重复确认记录提交。

上一阶段恰有八支队伍晋级时，可以在阶段文件的 `qualifiers` 数组中列出这八个队名，并用 `--strength anchored` 进行探索性对照。该模式保留动态模型对同组队伍的预测。对晋级队和直邀队之间的 64 种对阵，按 BO1 和 BO3 分别调整对数胜算，使晋级队平均胜率与原组合一致。它保留动态模型对不同对阵的相对排序，不使用本阶段赛果。首阶段没有这类分组，可直接用 `standard`。

### 用逐图选手表现修正胜率

```sh
python -m pickem train --history matches.jsonl --stage stage.json --lineups ranks.json --player-stats players.jsonl --strength increment --output forecast.json
```

这三种实验模式使用同一个比赛子集。请事先选好用于训练的非 Major 高水平赛事，程序按输入的比赛编号确定范围，不自动判断赛事级别。每个系列赛仍只在历史库里记录一次。

- `elite` 用这些比赛单独拟合队伍实力，再与标准模型逐场取平均。
- `player` 在相同的比赛上加入选手表现，仍与标准模型各占一半。双方任一队缺少数据时沿用 `elite`。
- `increment` 只把加入个人表现前后的胜率差加回标准预测。先逐月用过去的数据预测当月，再按过去各月的 Brier 分数拟合修正系数，系数限制在 0 到 1 之间并向 0 收缩。历史不足或没有正向贡献时沿用标准预测。

`players.jsonl` 每行包含与历史库一致的 `id`、`date`、`first`、`second`、`best_of`、`won` 和完整的 `maps`。双方顺序允许相反，比分、胜负和选手顺序须同步反转。这里每张图是含 `map`、`score` 和 `teams` 的对象。比分为两队回合数的数组，`teams` 按相同顺序放两个五人数组。每位选手填 `["稳定的选手ID", "比赛昵称", 击杀, 死亡, 助攻, ADR, KAST百分数]`，例如 `["p42", "nick", 18, 16, 5, 82.1, 72.0]`。同一选手转会后保留 ID，来源不同的 ID 须先对齐。

模型按天更新，先预测当天所有系列赛，再读取当天表现。赛前确认阵容优先，其次按日期选择近期出场记录或已发布的排名阵容。只有昵称时跳过对应多个 ID 的选手。逐图数据按 60 天半衰期衰减，最多回看 240 天，加入相当于 8 张图的中性先验。每队至少三名选手达到一张有效地图的权重才启用个人特征。队伍模型至少需要 100 场，个人模型至少需要 100 场双方都有可用特征的比赛。训练集限制在截止日前两年内，排除截止日前一天。实际统计数据需自行提供，仓库仅含算法与合成测试样例。

### 选手流动与分图比分

```sh
python -m pickem train --history matches.jsonl --stage stage.json --lineups ranks.json --confirmed earlier.jsonl --strength roster --output roster.json
python -m pickem train --history matches.jsonl --stage stage.json --lineups ranks.json --confirmed earlier.jsonl --strength club --output club.json
```

`roster` 在标准组合之外增加一个 Bradley–Terry 模型，两者各占一半。新模型用过去一年的比赛估计俱乐部、选手和双人组合对赛果的贡献，按 75 天半衰期衰减。选手转队后可以带走个人和共同出场的历史信息。排名快照中有多人使用同一昵称时，该期按队名区分。月度名单只能近似逐场首发，也无法替代个人技术统计。对临时换人，请在 `rosters` 填入赛前已确认的首发五人和公布日期。历史上只有 `--confirmed` 中晚于该公告的赛事记录才会应用该名单。`club` 用同一流程对照，新增模型不拆分选手贡献。

两种模式都可在历史和确认记录中加入 `round_scores`。例如 `maps` 为 `[["nuke",1],["mirage",0],["inferno",1]]` 时，比分可以填 `[[13,6],[9,13],[16,14]]`。按实际地图顺序排列，每对数字依次为第一队、第二队获得的回合数。缺失时省略该字段。至少有 100 场带比分的近期记录时，程序另行估计回合得分比例，每张地图权重相同。

校准使用训练截止日之前最多六个连续的 28 天窗口，每个窗口只用开始前的信息预测窗口内的比赛。至少需要三个有效窗口和 300 场有排名的校准对阵。历史不足时保留标准模型，某支队伍缺少排名时保留涉及该队的原始胜率。输出中的 `roster_fit` 记录可用对阵数、校准样本数或回退原因。两种模式均为可选实验，建议与同样输入的标准模型配对回测。

## 赛前选卡

```sh
python -m pickem optimize forecast.json --top 5 --seed 42
g++ -O3 -std=c++20 src/pickem/optimization/shortlist.cpp -o shortlist
python -m pickem optimize forecast.json --search-exe ./shortlist --draws 40000 --top 5
```

第一条使用多起点局部搜索。后两条编译并启用全组合搜索，Windows 把可执行文件名写成 `shortlist.exe`。在 16,384 次独立瑞士轮模拟上遍历全部 **10,090,080** 种合法作业，保留 2,048 份候选，再用独立样本复选。输出按复选分数排序，每张卡另附留出样本的过五概率。遍历所有填法保证覆盖搜索空间，模拟误差仍会影响候选排序。

## 瑞士轮实验选项与历史回测

```sh
python -m pickem swiss-forecast forecast.json --history matches.jsonl --form-sd 0.25 --output adjusted.json
python -m pickem optimize adjusted.json --recheck --draws 20000 --seed 42
python -m pickem swiss-replay forecast.json results.json --draws 20000 --seed 42
python -m pickem swiss-replay adjusted.json results.json --recheck --draws 20000 --seed 42
```

以下三项均可单独开启，默认关闭。它们对实际过关率的影响需要用更多赛事验证。

- `--history` 根据开赛日前的分图和选禁历史，在当前七图池上枚举 BO1 和 BO3 选禁。BO1 按 A 禁两张、B 禁三张、A 禁一张计算。BO3 按 A 禁、B 禁、A 选、B 选、B 禁、A 禁计算。双方各有一半概率成为 A 是模型假设。缺少明确选禁记录时用分图频率估计偏好。缺少分图实力差异时沿用原胜率。请只对原始赛前文件应用一次。
- `--form-sd` 设置队伍状态在单图对数胜算上的标准差。程序默认生成 256 组状态，每队在同一组中跨轮保持状态，BO3 偏移量按单图的 1.5 倍估计。每组对阵的平均胜率保持原值，已知赛果会更新各组权重。赛中枚举对这组有限状态精确求和。`--samples` 和 `--seed` 控制状态样本，独立于选卡模拟。
- `--recheck` 对每份入围作业保留八支晋级队和两支 0–3，复选时比较 28 种 3–0 放法。仍以至少命中五格的概率排序。

回测文件 `results.json` 是五轮比赛组成的数组，每轮依次含 8、8、8、6、3 个 `[胜方, 负方]`。使用真实开赛日前可获得的输入生成赛前预测，保持 `completed` 为空。工具先确定排名第一的作业，再检查全部对阵并计分。`held_out_pass_rate` 是模型模拟的过关概率，`count` 和 `passed` 是历史赛果下的实际命中数和是否过关。同一阶段用多个随机种子复跑只能检验抽样波动，统计阶段数时只算一次。

### 历史禁选、回合表现与首轮赔率

```sh
python -m pickem evidence forecast.json --history scored.jsonl --mode detail --confirmed earlier.jsonl --quotes quotes.jsonl --lock 2025-01-02T00:00:00Z --output enhanced.json
```

从未调整的赛前预测开始。地图和赔率可以单独使用。省略 `--history` 和 `--mode` 时只调整首轮，省略 `--quotes` 和 `--lock` 时只使用历史比赛。没有已确认的前一阶段时省略 `--confirmed`。如果还要模拟临场状态，请把状态调整放在最后。

- `bp` 使用既有七图禁选模型，对所有可能顺序及双方先后手求平均。历史比赛的 `veto` 是按顺序排列的 `[队名, "pick" 或 "ban", 地图]` 数组，不填自动留下的决胜图。当前阶段的实际 BP 不得提前填入。
- `margin` 再读取与 `maps` 一一对应的 `round_scores`，每项是两队按历史记录顺序排列的回合得分。把平滑后的回合胜率换算成 25 回合中至少赢 13 回合的概率，与该图胜负各取一半，作为地图表现指标。它近似衡量分差，不模拟实际加时规则。
- `detail` 允许在每场历史比赛增加 `"regulation": {"nuke": [12, 7, 6, 13]}`。四个整数依次是两队常规非手枪局获胜数和两队首杀数，例子对应这张图打了 21 回合。只用于 MR12，排除两次手枪局和加时。至少有 8 个有效回合且首杀覆盖率不低于 80% 时，分差部分的一半由常规非手枪局胜率和首杀占比均分。没有细节则退回比分，没有比分则只用胜负。历史记录留出开赛前一天，确认记录可补回已结束的比赛，编号一致时检查赛果并保留历史分图。

赔率文件每行一条双边十进制报价，须核实为赛前的系列赛胜负市场。以下是合成示例。

```json
{"stage":"2025-01-02","first":"A","second":"I","best_of":1,"source":"sample","market":"match_moneyline","phase":"prematch","starts_at":"2025-01-02T09:00:00Z","captured_at":"2025-01-01T17:00:00Z","decimal_first":1.5,"decimal_second":2.8}
```

时间须含时区。将 `--lock` 设为实际锁定时间与阶段日期 UTC 零点两者中较早者。只接受该 UTC 日期内开赛的首轮对阵，报价须严格早于锁定和开赛。每个来源取最后一条合格报价，按两边倒数归一化去除水位，再取各来源概率中位数。首轮目标值为市场与模型原概率的均值。只改变该场的对数胜算，不改后续轮次。来源时间有疑问时排除整条报价。禁止把赛中数据或赛后补录的收盘价标为赛前报价。

### 历史位置、选图表现与对手风格

```sh
python -m pickem playstyle forecast.json --history scored.jsonl --events permitted.json --lineups ranks.json --stage stage.json --profiles profiles.jsonl --confirmed earlier.jsonl --output adjusted.json
```

这是可选的 BO3 修正。输入为赛前预测和历史比赛，`--events` 是允许拟合的历史赛事名称 JSON 数组。做 Major 回测时请排除 Major 正赛，不要按赛果筛选训练名单。可以省略阵容、个人档案和上一阶段确认记录，缺少个人资料时只使用地图特征。每份对阵预测先独立运行这一命令，再用 `--joint-model` 联合选卡。若加入赔率，先修正风格再处理首轮。未支持把同样的修正套用到 BO1。

模型按先后顺序读取历史。每个比赛日先计算全部特征，再更新赛果和禁选记录。三场有效历史权重是使用地图特征的下限。回看 180 天，60 天半衰期，分别统计自选图和对方选图上的超预期表现、选图集中度、首禁对对方常选图的覆盖，以及在对方偏好地图上的应对能力。它们只能部分反映战术。

`--profiles` 每行一个选手在一个发布日期的历史档案。下例为合成数据。

```json
{"handle":"example","published":"2025-04-02","through":"2025-03-31","maps":30,"job":"IGL","attack":"Spacetaker","defense":"Rotator","oap_t":24,"oap_ct":20,"podt_t":22,"pokt_t":18,"adnt_rank_t":0.51,"adat_rank_t":0.62}
```

- `published` 是公开日期，`through` 是统计截至日期。使用赛前已公布且统计期结束不超过两年的最近版本。姓名需对齐排名表，先排除已知重名和不确定的身份。两个阵营的位置必须都已知，个人至少有 10 张图，两队各至少匹配 3 人。缺失角色填空字符串。转会后仅保留历史经验。
- `attack` 接受 AWPer、Spacetaker、Lurker、Half-Lurker。`defense` 接受 AWPer、Anchor、Rotator、Mixed。`job` 可省略，用于标识历史指挥经验。两侧 `oap` 是参与首接触的回合百分比，`podt_t` 和 `pokt_t` 分别为 T 方死亡后被队友补枪、击杀属于补枪的百分比。距离指标是到最近队友及队伍中心的队内相对排名，取值 0 至 1。
- 每次训练最多使用两年内的记录，按 `training_cutoff` 冻结参数。每组至少 100 场有信息的训练样本和 100 场此前按月预测的有效样本，才可能启用。按先前的 Brier 分数学习各组的收缩系数，负值归零。四组相加后，对数胜算的改变量限制为 ±0.25。输出的 `style_adjustment` 给出分组、有效样本数、系数和受影响的对阵数。`--raw` 仅用于对照，它绕过按月检验的权重，仍保留拟合样本门槛。

### 队伍状态波动与六档战绩预测

这两个实验都在常规预测完成后运行，不改变默认选卡流程。

```sh
python -m pickem stage-records forecast.json --history matches.jsonl --lineups ranks.json --stage stage.json --confirmed earlier.jsonl --mode variance --output variance.json
python -m pickem stage-records forecast.json --history matches.jsonl --lineups ranks.json --stage stage.json --events events.json --mode both --output alternative.json
python -m pickem optimize alternative.json --draws 100000 --seed 42 --top 5
```

如有已确认的前阶段比赛，可在任一模式添加 `--confirmed earlier.jsonl`。可选的 `--stage` 读取已公布阵容与排名别名，阶段日期、训练截止日和种子顺序须与预测文件一致。请使用未添加状态波动或战绩修正的赛前文件。

- `variance` 按天更新高斯近似的实力和方差。休赛时间越长，旧数据的影响越低。确认更换选手时，按五人中更换的比例把方差拉回初始值，不直接降低实力均值。每队在一次模拟内共享同一次状态抽样，跨模拟平均的对阵胜率保持原值。
- `records` 直接估计每支队的六档战绩概率。输入 `--events` 为允许训练的赛事名称 JSON 数组，名称与历史库的 `event` 完全一致。请分开命名不同阶段，留出要检验的赛事。程序按每个名称下最早 33 场检查队数、重复对阵、同战绩配对与最终名额。第 33 和 34 场若在同一天，无法确认边界时跳过。能找到合规顺序并不代表已核实当时的种子顺序或全部配对规则。
- `both` 同时应用这两种修正。用同一组合对多份预测运行后，可以将各输出作为联合选卡的输入。

直接预测使用每个历史阶段开始前的实力、排名积分和不确定性。仅使用在训练截止日前一天之前完赛的辅助阶段。少于 4 个阶段时不做战绩修正。`record_fit_count` 记录实际可用阶段数。`record_target` 的行按种子顺序排列，列依次为 0–3、1–3、2–3、3–2、3–1、3–0。每行和为 1，各列合计依次为 2、3、3、3、3、2。

直接概率用于调整完整模拟路径的抽样权重。将各队目标概率与模拟频率之比的乘积开四次方，再限制到 1/3 至 3 倍。此步骤保留整阶段走位，不保证调整后的分布精确等于目标。含 `record_target` 的文件仅用于赛前模拟和完整历史回测。赛中更新及精确全胜分配请使用原预测。

### 多模型共同选择整张作业

```sh
python -m pickem optimize standard.json --joint-model elite.json --joint-model player.json --criterion regret --draws 100000 --seed 42 --top 5
python -m pickem swiss-replay standard.json results.json --joint-model elite.json --joint-model player.json --criterion regret --draws 100000 --seed 42
```

先用同一阶段的赛前数据生成几份对阵预测。各文件的日期、种子顺序与赛制必须一致，不能含当前阶段的赛果。每份预测可以包含多个加权子模型，比较时每份文件算一种情景。相近模型可能共用数据，不能当成独立证据。

每种情景先用多起点搜索找出候选作业，再对该情景的第一名枚举所有两队换位和 28 种全胜分配。换位也包括未选中的队伍。合并去重后，所有情景都在同一个候选集上重新模拟，目标始终是至少猜对五格。这是局部搜索，不能保证找到全部合法作业中的最优解。

| `--criterion` | 如何确定第一推荐 |
|---|---|
| `regret`（默认） | 每个情景下，先算每张卡离该情景最佳卡差多少过关率。选出最大差距最小的卡。 |
| `mean` | 选择各情景平均过关率最高的卡。 |
| `floor` | 选择各情景中最低过关率最高的卡。 |

并列时优先平均过关率，再看最低过关率，最后按种子对应的位掩码排序。`comparison` 列出三种规则的第一推荐，并用 `primary` 展示只按主模型从同一候选集选择的结果。回测只给事先指定的规则计分。

每种情景按 `--draws` 分别模拟三批，依次用于找候选、复选和独立估计。不同情景使用相同随机数，三批之间相互独立。复选阶段的最大差距见 `max_regret`。独立估计见 `held_out_by_model`，顺序为主文件及各个 `--joint-model`，平均值和最低值见 `held_out_mean` 和 `held_out_floor`。`held_out_pass_rate` 仅代表主模型。所有数值都是模拟估计，最低值也不能保证实际过关。联合选卡需单独使用，不能与 `--search-exe`、`--recheck`、`--role-model` 或 `--precise-roles` 同用。

### 复核首选卡

如果几次搜索的首选不同，可以把已有作业放进同一批模拟中比较。此命令只做赛前复核，不读取真实赛果，也不会修改原预测文件。

```sh
python -m pickem card-stability standard.json elite.json player.json --cards cards.json --seed 932581 --output audit.json
```

每份模型文件必须有相同的阶段日期、种子和赛制，不能含已完赛轮次或战绩重加权。提供的 `cards.json` 是作业数组，**第一张是原卡**。每张卡的格式如下，示例队名须替换成模型里的队名。

```json
[
  {"3-0":["A","B"],"advances":["C","D","E","F","G","H"],"0-3":["O","P"]},
  {"3-0":["A","C"],"advances":["B","D","E","F","G","H"],"0-3":["O","P"]}
]
```

省略 `--cards` 时，工具先按 42、808、2026 三组随机种子生成原有搜索结果。复核种子应与生成这些卡时的种子不同。输出路径须是新文件，省略 `--output` 时打印到标准输出。

1. 每个模型默认用 6 万条路径发现候选，再围绕已有卡和各模型偏好的卡枚举换位。所有候选在同一范围内比较。
2. 各模型分别用四批、每批 25 万条新路径排序。`winner` 是四批合并的首选。`block_agreement` 表示有几批各自也选了它。`regret_gap` 是前两张卡在最大遗憾指标上的差距。
3. 选定后，各模型另抽 50 万次，原卡与合并首选在每个模型内共用相同赛果。查看 `anchors[0].paired_vs_winner`，`delta` 是合并首选减原卡的平均过关率差，`0.01` 即 1 个百分点。`gained` 和 `lost` 是所有模型中仅有一张卡过关的模拟次数。
4. 只有各模型差值都非负，并且平均差减去 1.96 倍模拟标准误后仍高于 0.5 个百分点，`switch` 才为真。`selected` 是按该条件保留或更换后的卡。比较其他原卡只供诊断，不会据此切换基准。

`--discovery`、`--per-block`、`--blocks`、`--validation` 分别设置候选发现、每批排序、批数和最终复核的计算量。这个误差范围只描述固定模型的抽样误差。输入资料、模型本身和真实赛果都有额外不确定性。

### 多模型比较 3–0 的放法

```sh
python -m pickem optimize forecast.json --role-model roster.json --role-model dynamic.json --top 5
python -m pickem swiss-replay forecast.json results.json --role-model roster.json --role-model dynamic.json
```

该实验先锁定主模型第一推荐的八支晋级队和两支 0–3，随后比较全部 28 种 3–0 分配。每个模型都计算每种放法与其最优放法相差多少过五概率，程序按各模型中最大的差值 `max_regret` 从小到大排序。并列时优先主模型复选分数高者。`selection_by_model` 先列主模型，再按命令顺序列备选模型。`held_out_pass_rate` 仍使用主模型的独立留出样本。所有输入都必须属于相同日期、种子顺序和赛制，且不得含当前阶段赛果。此策略不保证提高实际过关率。

### 精确计算 3–0 走位

```sh
python -m pickem unbeaten forecast.json
python -m pickem optimize forecast.json --precise-roles --draws 20000 --seed 42
python -m pickem placements forecast.json card.json --draws 20000 --seed 42
python -m pickem swiss-replay forecast.json results.json --precise-roles --draws 20000 --seed 42
```

`pickem unbeaten` 枚举前两轮的 65,536 种赛果，再计算第三轮全胜组两场 BO3 的四种结果。第二轮败者组的赛果也影响第三轮的对手成绩排序。输出包含每队走到 1–0、2–0、3–0 的概率，达到相应战绩后的对手分布，以及全部 120 对队伍同时全胜和在全胜时相遇的概率。概率在输入模型下精确计算。开启跨轮状态时会枚举所有给定状态，状态越多耗时越长。

`--precise-roles` 先按原流程选第一张作业，再固定八支晋级队与两支 0–3，重排 28 种 3–0 放法。程序额外使用两批各 `--draws` 次模拟，一批复选，另一批独立估计过关概率。复选时把样本分成两半，用另一半估计给定全胜组合时的过五概率，再用精确的全胜组合分布修正抽样误差。排序依据是修正后的 `selection_score`，原始模拟比例见 `raw_rate`。最终过关概率请看 `held_out_pass_rate`。过五仍需模拟，精确计算的范围仅限全胜路径。该选项不能与 `--role-model` 同时使用。

如果已有自己的作业，用 `pickem placements` 直接输入含 `3-0`、`advances`、`0-3` 的单张作业文件，或传入 `pickem optimize` 的输出使用第一张。输出 `original` 标记原放法。所有这些命令均使用赛前预测。

### 开局状态实验

```sh
python -m pickem opening forecast.json --history matches.jsonl --confirmed earlier.jsonl --output opened.json
python -m pickem unbeaten opened.json
```

历史记录可用 `event` 指定唯一赛事标识，避免把不同届次合并。至少需要 300 场有赛事标识的历史 BO1 或 BO3。没有上一阶段时省略 `--confirmed`，否则只传本届已完赛的前序阶段。程序把参加前序阶段的队伍视为已经开赛。因历史只有日期，队伍首次出赛当天的所有场次都作为首日样本，同一天不互相更新。模型比较首日和其他比赛日表现，控制实力、休赛时间与近期成绩。输出的 `opening` 是按种子顺序排列的八场首轮对数胜算调整值，只作用于第一轮。首轮结束后，其结果仍会更新各模型的权重。此实验尚未证明能提升实际过关率，默认关闭。

## 赛中算分

在本地 `forecast.json` 中添加 `cards` 和 `completed`。前者是“作业名 → 十格”的对象，十格对象包含 `3-0`、`advances` 和 `0-3` 三个队名数组。后者按轮列出已完赛的 `[胜方,负方]`，当前轮可以只填一部分。可以一次计算多份作业。

```sh
python -m pickem exact-swiss forecast.json --draws 50000 --seed 42
python -m pickem exact-swiss forecast.json
```

第一条适用于开赛前和任意轮次。第二条适用于至少打完两轮时，逐一计算所有剩余赛果的概率。两轮刚结束时还有 17 场，共 131,072 种走向。工具按战绩、对手成绩、种子和交手历史重算配对，并根据已知赛果更新模型权重。输出含每张作业的过五概率和命中 0 到 10 格的分布。

自带胜率时，输入包含 `seeds`、`all_bo3` 和 `models`。每个模型需要正数 `weight` 和按种子顺序排列的 16×16 `bo3` 矩阵；混合赛制还需要 `bo1`。第 i 行第 j 列表示 i 战胜 j 的概率，反向两格之和须为 1。传入赛前矩阵可避免对已完赛结果重复计权。所有比赛、名单、模型输出和参赛者作业由调用者在本地提供。

## 八队淘汰赛

在最后一个瑞士轮阶段开赛前生成的 `forecast.json` 中加入 `playoffs` 字段。以下示例的队名需要替换为 `seeds` 中的原名。前两场八强赛的胜者在一侧半决赛交手，后两场在另一侧。八强和半决赛为 BO3，决赛 `final_bo` 支持 3 或 5。

```json
{
  "playoffs": {
    "quarters": [["A", "B"], ["C", "D"], ["E", "F"], ["G", "H"]],
    "final_bo": 5,
    "swiss": [["A", "C", 2, 1], ["E", "B", 1, 0]]
  }
}
```

```sh
python -m pickem playoffs forecast.json --target 2
python -m pickem playoffs forecast.json --target 2 --form adaptive --seed 42
```

程序逐一比较 128 张作业在 128 种赛果下的得分。目标 `--target` 为还需靠赛果完成的任务数（1、2 或 3），请提前扣除按时提交七格的任务。八强至少猜中两队、半决赛至少猜中一队和冠军正确各算一项。输出包含推荐作业、达标概率、各任务概率和完成 0 至 3 项的概率分布。概率相同优先选择平均完成任务更多的作业。

默认 `frozen` 直接沿用赛前 BO3 胜率和模型权重。可选 `adaptive` 根据瑞士轮比分估计不调整、轻度调整和较大调整的权重，`fixed` 仅使用较大调整。两种调整模式都需要在 `playoffs.swiss` 中按 [胜队, 负队, 胜队地图数, 负队地图数] 提供同一个阶段的已结束比赛，每场一次。请使用尚未吸收这些赛果的赛前矩阵。淘汰赛工具只读取 `seeds`、`models` 和 `playoffs`。

状态调整使用同一支队跨轮共享的随机实力偏移，默认抽样 8192 次。基础模式根据相同的单图胜率换算 BO5。以下选项用于单独检验地图和淘汰赛历史的影响。

### 地图与淘汰赛历史

```sh
python -m pickem playoffs forecast.json --history matches.jsonl --adjust maps --target 2
python -m pickem playoffs forecast.json --history matches.jsonl --adjust knockout --target 2
python -m pickem playoffs forecast.json --history matches.jsonl --adjust combined --target 2
python -m pickem playoffs forecast.json --history matches.jsonl --adjust robust --target 2
```

这些模式使用 `frozen` 和预测文件顶层的 `date`，只读取该日期之前的历史。新版 `pickem train` 会保存日期和地图池。旧预测文件需补上 `date`，涉及地图时还要补上 `map_pool`，按当时赛制填七张不同的地图。战队名称要与历史记录一致。除了基础训练格式，历史记录还可提供以下字段。

- `veto` 按顺序记录作出决定的队、动作和地图，例如 `[["A","ban","nuke"],["B","ban","ancient"],["A","pick","mirage"]]`。只记录实际选择，跳过剩余的决胜图。
- `playoff` 为布尔值，标记已确认的淘汰赛。可用 `verified` 填入确认该标签的日期。若通过完整赛程推断淘汰赛身份，填赛事结束日，防止提前使用后来才知道的标签。

`maps` 使用最近 180 天的分图和选禁记录，按时间衰减，并根据对手强度调整分图表现。缺少选禁记录时，以实际打过各图的频率估计偏好。双方各有一半概率先选，枚举两轮禁图、两次选图及决胜图。BO5 只禁两张图。程序按不同地图各自的胜率计算赢下多数地图的概率。

`knockout` 在历史 BO3 和 BO5 上共同学习基础实力和淘汰赛差异，特征含近期表现、对手实力和淘汰赛经历。过去两年有至少 70 场已确认淘汰赛时才拟合；样本不足时沿用原先的队伍实力，输出 `knockout_fitted` 标记。新队的修正幅度会随参赛场数减少。

`combined` 同时应用两项修正。`robust` 比较基础、地图、淘汰赛和组合四种方案。对每张作业，计算它在各模型下与该模型最佳作业的达标概率差，选最大差值最小的作业。输出 `max_regret` 为最大差值，`success_by_model` 为各自的达标概率，其余概率使用四个模型的等权平均值。

## 职业 Demo 研究

`pickem_experiments.demo_rounds` 提供可选的回合分析函数。默认的赛前预测保持独立，仓库中不包含第三方 Demo、逐帧坐标或逐场原始赛果。

- `engagements` 接收扣除生命值的伤害和击杀事件，输入顺序为 tick、进攻方阵营、进攻者、受击方阵营、受击者。阵营取 `t` 或 `ct`。从冻结结束统计到回合结束，默认每秒 64 tick。同一时间双方首次造成伤害时不判定先后。补枪要求另一名队友在五秒内击杀原击杀者，每次回击只匹配最近一次死亡。
- `shape` 使用按时间排序、五名选手一致的坐标和区域快照。固定时点预测只传入当时已知的快照。三维直线距离无法反映墙壁、视线或实际通行时间。
- `economy_features` 只读取常规回合冻结结束时双方的装备、余额、花费。用早期赛事的 `fit_rounds` 估计进攻方胜率。每回合用实际结果减去该概率，若目标队在防守方则取反，再按地图求平均。
- `DemoForm.add` 每张图只接收一次该平均差值。查询时使用过去 2 至 60 天的地图，半衰期 30 天，加入八张表现为零的等效地图。任一方不足三张时放弃修正。用更晚的独立比赛拟合 `fit_offset`，保留最后一批完整赛事检验。样本不足 100 场或方向相反时权重为零。`offset` 将修正限制在 ±0.15 对数几率内。

首伤、首杀、补枪和赛后汇总均不得作为同一场比赛的赛前输入。不同模型的回测应共享截止日、赛程和随机种子。新增特征应在独立赛事中验证后再考虑接入默认预测。

## 历史协同与地图分析

`pickem_experiments.coordination` 是可选研究模块。它不改变默认的瑞士轮选卡流程。只输入预测截止日前有记录的比赛，避免用预测对象的真实出场阵容、选图或路线修正赛前胜率。

1. 对每张地图建立唯一标识。按选手而非固定阵营追踪换边，确认比分、完整回合、阵容、逐人坐标时间线和赛前队名匹配情况。
2. `reply_pairs` 以死亡时间、击杀者和死者为输入。只给死亡时仍存活的队友记一次潜在机会。五秒内击杀原击杀者算作补枪，一次回击只计最近一次损失。用相同的 tick 单位，并事先排除回合结束后的事件。存活不代表能看见对手。
3. `contact_zone` 使用首次对敌造成生命值损失时进攻方选手所在的区域。两边同时造成首伤或同刻区域有歧义时跳过。`proximity` 在固定时点计算五人的两两三维距离。
4. `Ledger.add(row, ordered)` 接收一张图的历史统计。`ordered` 为与两组阵容同序的队伍标识。`row` 包含 `uid`、ISO 日期 `day`、`map`、两组五人名单 `rosters` 和三种行数据。每条 `pairs` 为死者、队友、机会数和补枪数。每条 `spacing` 为两名队友、采样数和总距离。每条 `zones` 为进攻方名单下标、区域、首伤样本数和进攻方首伤数。
5. `Ledger.profile` 限定赛前 2 至 180 天内的历史，半衰期 60 天。当前名单需要有五人，历史图至少三人相同且至少三图。计算队友补枪率、相对同一选手与其他队友搭档时的差异，以及队内距离。小样本向基准收缩。
6. 用同一截止日的 `Ledger.reference` 和两支队伍的历史画像调用 `contrast`。按图比较进攻方常出现的区域和防守方相对该区域平均值的首伤劣势。双方对换会使全部特征反号。只有地图已公布时才传 `map_name`。
7. `fit_correction` 只估计四个修正系数，输入历史差值向量、原始模型的赛前对数几率和真实胜负。少于 150 个样本返回零系数。`correction` 将总修正限制在 ±0.15 对数几率内。训练、验证和最终评估按时间与赛事分隔，概率误差和瑞士轮过关次数分别检查。

## 保五敏感度与赛前留档

在仓库目录内执行下列命令。三个输入文件为同一阶段、相同种子顺序和赛制的赛前预测。card.json 只包含一张作业的 `3-0`、`advances`、`0-3` 三组队名。rounds.json 是五轮由 [胜者, 败者] 组成的数组。将 LOCK 替换为已核实的带时区 ISO 截止时间，将 DIGEST 替换为留档时输出的 SHA-256。

```powershell
python -m pickem decision-audit card.json primary.json elite.json player.json --draws 20000 --seed 42
python -m pickem prospective freeze snapshot.json primary.json elite.json player.json --lock LOCK
python -m pickem prospective score snapshot.json rounds.json --sha256 DIGEST
```

- 审计输出按输入预测等权混合。每个输入独立生成两批模拟，用第一批选填法，第二批估计效果。开局压力测试分别将第一支队伍的对数几率增减 0.4，重加权整个瑞士轮路径。只重分配已选八支队伍中的两个全胜名额。`gain_switch` 为适应变化后相对维持原先平均概率最优分配的增量，可能为负。各轮 `derivative` 表示该对阵的对数几率微调时，整张固定作业过五概率的一阶变化，已经计入对阵出现概率。
- 留档默认种子 42，每种输入每批十万次，记录稳健联合方案和两张简单对照。已有路径不覆盖，超时不写入。应将摘要另外保存，文件内置摘要可发现意外改写，无法单独证明创建时间。程序依赖本地时钟，输入中所有信息的可用时间仍须核实。留档只在手动执行时运行。

## 同一赛事内的状态延续

`pickem_experiments.event_form` 提供研究用接口，不改变默认选卡。用 `Contest` 表示一场比赛，字段依次为赛事标识、比赛日期、双方、BO 类型、第一支队的赛前胜率及其胜负。传入的胜率必须在赛事开始前冻结。避免使用同一赛事后续对局的结果回填先前的概率。

- `forecast_event(games, sd)` 在每个比赛日结束后更新队伍状态分布，同一天的对局不能互相影响。先校准每场对局的边际概率，然后用高斯求积近似队伍状态。逐日更新仅保留队伍各自的边际分布。
- 对每项独立的历史辅助赛事调用 `evidence(games)`，取返回值的第一项。只为此前已有比赛日记录且双方未曾碰面的对局计分。拟合时传入的证据行必须对应不同赛事。
- `attach_form(data, events)` 按 `training_cutoff` 或阶段日期选择状态标准差。只使用至少两天前已结束的赛事，少于 30 项或 500 场有效观察时保持原预测。状态标准差从 0 至 0.6 逐档选择，采用固定惩罚限制大幅波动。用于瑞士轮时由已有模拟器生成全阶段共享状态，同一对阵开赛前的平均胜率保持不变。

该接口用于比较假设。独立赛事中的单场改善不足以证明至少命中五格的概率更高。

## 备选评级与换卡检验

这些 Python 接口用于研究，默认推荐流程保持不变。

- `independent_ratings.blend_ratings(forecasts, history, confirmed=(), share=.25)` 返回混合后的赛前预测列表和三套评级矩阵。历史使用 `temporal_features.read_series` 的输出。普通记录排除开赛当天及前一天。已核实的早期赛果可通过 `confirmed` 补入。三种方法分别拟合带正则化的 Bradley–Terry 模型、逐日更新的高斯实力模型和按对手调整的回合比分模型。回合比分缺失的比赛不进入第三项，缺少全部相关资料的队伍使用先验均值。三个估计共享比赛来源，不能视为三份独立证据。
- `seed_effect.adjust_seeds(data, observations)` 返回调整后的预测和种子相差八位时的对数胜算修正量。每个 `SeedObservation` 需有整届赛事结束日期、两个从 1 开始的种子号、赛前第一队胜率及其胜负。只用 `training_cutoff` 至少两天前结束的赛事，整届使用相同截止日期。系数限制为非负，历史不足时靠正则化向零收缩。没有合格历史时保留输入。以上两种调整均应在添加首轮、状态或战绩修正之前使用。
- `card_comparison.compare_cards(forecasts, incumbent, challenger, seed=...)` 用独立于选卡的新随机种子，在同一批赛果上对比两张既定作业。每个模型独立抽样，每次按命中至少五格计分。默认各模型的通过率差均不为负，且平均差减去 1.96 倍模拟标准误后仍超过 0.5 个百分点，才建议换卡。返回值包含每个模型挽回和丢失的模拟次数。该误差只反映抽样波动，无法衡量模型是否可靠。不要在同一批检验样本中反复挑卡。

## 赛前公开预测与历史市场数据

`pickem_experiments.external_signals` 是可选的研究工具。传入两份或更多同阶段的赛前预测和一个作业 JSON 数组。每条作业包含 `stage`（阶段日期）、`published`（含时区的发布时间）、`author`（唯一作者）、`source`（来源）和 `card`（含 `3-0`、`advances`、`0-3` 三组队名）。队名与输入预测一致。截止时间取实际锁卡时间与阶段首日 UTC 零点中的较早者。

```sh
python -m pickem external-signals model1.json model2.json --ballots ballots.json --lock 2025-01-02T00:00:00Z
```

工具按 3–0、普通晋级、未选、0–3 的顺序做两两比较，同档不分高低。全票偏好对应的 BO3 信号上限为 75%，BO1 另做收缩。该信号占 20%，其余保留原预测。分别选出原卡和候选卡，再用独立模拟检验换卡。输出 `card` 为最终选择，`switch` 表示是否更换。没有合格作业时沿用原卡。不同时间发布的同一作者作业需要事先去重。若仅有日期，程序按该 UTC 日结束判断，来源时区不明时只能做探索分析。网页上的发布日期无法证明内容未曾修改。

可用 `from pickem_experiments import external_signals, evidence` 导入两个模块。历史二元预测市场可用 `external_signals.bucket_quote` 转换为 `evidence.opening_market` 接受的输入。每条采样点包含 Unix 秒 `timestamp`、区间秒数 `resolution_seconds`、第一支队伍的价格 `price`。调用方须核对完整系列赛、两个选项顺序和赛前市场开放时间。程序排除结算点、越界价格及未完整落在截止前的区间。没有合格数据时返回 `None`。市场和公开作业分别评估，默认选卡不自动引入外部数据。
