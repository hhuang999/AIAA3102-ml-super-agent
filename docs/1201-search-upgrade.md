# SuperAgent 1201 搜索与选模复盘

正式运行基线为 `21268ce686d2d253decdc7544eed8f9f7b648563`。搜索、候选配方和选模实现提交为 `4d6ae1fb6a88a5d5dcc77669cbbe67b51c282857`。课程按冻结提交在指定指标上的排名评分，每题最多 4 分。两道已发布题的指标均为 Accuracy。开发实验使用训练集和搜索验证集，正式测试成绩用于回顾既有交付。

## 正式运行的证据

| 1201 正式运行 | 搜索验证 | 冻结测试 | 已结算 | 墙钟 |
| --- | ---: | ---: | ---: | ---: |
| 标题分类 | 79.04% | 76.42% | ¥8.652714 | 3h57m03s |
| 优惠券预测 | 77.59% | 77.81% | ¥18.178857 | 3h02m48s |

- **标题搜索很晚才把算力集中到一个强方向。** 最佳是第 26 步的 DeBERTa 双编码器、小样本先验和排序特征。Core 启动后 1h13m08s 拿到，累积 ¥4.010112。之后 2h43m33s 又花 ¥4.642602，完成 27 个候选，其中 11 个失败。冠军用 6,640 条拟合，1,661 条选轮，内部 Accuracy 第 2 轮 77.84%、第 4 轮 76.70%。先比较固定轮数和全训练集重拟合。盲目延长训练有负证据。
- **优惠券的失败成本值得优先压掉。** 132 个候选中 33 个运行失败、8 个卡在审查或协议，直接关联已结算 ¥5.050853。另有 9 个成功候选与更早候选的完整验证标签向量一致，直接关联 ¥1.448314。按节点关联费用统计，独立于节点的共享费用未分摊。原始记录中有 5 个 CatBoost 类别类型错误和 2 个局部类序列化错误，可由固定配方避免。正式搜索最后仍有一次有效刷新，需保留尝试新方法的机会。
- **两题都有互补性，前三硬投票用得不好。** 标题冠军与次佳在 940 条上分歧 188 条，各独对 102 和 86 条。券题冠军与最强异支 LightGBM 在 2,030 条上分歧 164 条，各独对 89 和 75 条。原前三硬投票在两题各少答对 11 条。1201 候选库只保存硬标签。11 月 30 日库的概率结果可作历史对照。按样本 ID 分五折，用另外四折排名，相同前三成员的硬投票与概率均值在标题上分别答对 752 和 747 条，在优惠券上分别答对 1,557 和 1,560 条。候选训练与生成曾使用完整搜索验证，这些分数只能说明在既有候选库里如何选。

原始证据见 `run_result/20261201-21268ce_SuperAgent_course_results.tar.gz` 中的 `operations.sqlite`、`decisions.jsonl`、`search_tree.json`、逐节点脚本和验证预测。较早的概率对照来自 `run_result/SuperAgent_Course_Final_Runs_20261130.zip`。

## 已实现的升级

| 改动 | 现有证据 | 何时放弃或改回 |
| --- | --- | --- |
| 在匹配的预训练模型已缓存、GPU 和余量充足、可并行时，首批同时训练便宜基线与预训练候选。保留后续开放探索。 | 服务器 A6000 轻量入口试验只取标题训练内 384/128/96 行，两槽都完成。首个基线约 20 秒。Agent 选本地 DeBERTa 并完成冻结验证，Accuracy 38.28%，低于基线 51.56%，最终保留基线。整次 ¥0.272551，约 6m39s。此试验验证调度与回退，几百条样本上的微调结果支持小数据谨慎分配。 | 若多道新题上强路线持续挤掉更有效的低成本候选，收紧数据规模和生成/训练时间条件。 |
| 在已观察到实际改进幅度、近冠军还有可行改进时，优先给其付费，并保留固定探索回合。 | 按派发信息回放，标题 25 次 refine 中有 3 次符合替换，券题 57 次中有 0 次。标题这三次的父模型落后 3.94–4.57 个百分点，可见最大成功编辑幅度 3.40 点。对替换后的成绩没有反事实观测。 | 如果同预算重复对照经常错过后半程的跨支跃升，减弱该优先级。 |
| 混合表格允许零 API 的 CatBoost 与 ExtraTrees 组合。二元比较文本的轻量候选允许对训练中重复出现的对象估计正则化残差。 | 券题固定三折，旧树、CatBoost、组合分别答对 6,058、6,063、6,115 条，指定搜索验证上组合与旧树同为 1,534/2,030。标题重复对象在三个训练内随机划分共净增 64 条。按比较图连通分量留出未见对象时预测一致。 | 完全未见对象上不预期残差带来收益。若后续组合的分组或时间留出增益无法重现，保留更强单模。 |
| 每个选模半折重排成功候选，按分支上限筛选，锚定首名并挑两个互补硬投票成员。发布从保有可重载权重的候选中选择。 | 要求完整验证增益，并且交叉拟合增益超过一个配对标准误和最低增益。1201 标题与券题折外投票分别净损 3/5 条，均保留单模。三次五折外层回放，标题均值持平，券题 +0.033 点。11 月 30 日库标题 −0.106 点，券题持平。人工构造的重复前三、不同错误候选能被选出。 | 继续以外层留出或新题比对。如果门槛长期损失真实增益，再改变候选数或接受门槛。配对误差是给定预测的行级波动估计，难以覆盖全搜索的选模偏差或组内相关。 |

## 更接近最终得分的对照

### 优惠券

训练集 8,117 行按完整特征分组，3 折外层验证。不读指定测试或搜索验证。三个模型家族、两个种子、全量与半量折训练共 36 次拟合，60.2 秒，API ¥0。

| 固定方法 | 半量折训练 | 全量折训练 |
| --- | ---: | ---: |
| CatBoost | 72.38% | 75.58% |
| ExtraTrees | 72.38% | 74.84% |
| LightGBM | 71.97% | 74.30% |
| CatBoost 与 ExtraTrees 概率等权 | 72.98% | 75.80% |
| CatBoost 与 LightGBM 概率等权 | 72.45% | 75.48% |
| 三族概率等权 | 72.71% | 75.56% |
| CatBoost 双种子平均 | 72.42% | 75.43% |

固定 CatBoost 和 ExtraTrees 组合相对 CatBoost 单体改对 176 条、改错 158 条，分折净变化 +4、+16、−2。将训练行从约 2,700 增至 5,400 的收益更大。优先给强原生类别模型充分训练，再比较小组合。在确定训练内有稳定净增前，较复杂的 stacking 和更多种子排在后面。

### 标题

每组从允许的训练数据取 2,800 条拟合，按比较图连通分量留出约 1,660 条，无任何同名对象跨组。比较固定词法配方、两次 ModernBERT 微调、双向推理、种子平均、与词法概率等权。模型权重来自服务器已有的 `answerdotai/ModernBERT-base` 快照 `8949b909ec900327062f0ebf497f51aef5e6f0c8`。新架构在更少训练行和未见对象上的结果评估冷启动与样本效率，和原正式搜索分数没有直接可比性。

| 固定方法 | 留组 1（1,667 行） | 留组 2（1,663 行） |
| --- | ---: | ---: |
| 词法单模 | 63.35% | 65.36% |
| ModernBERT 单次正向 | 52.55% | 49.37% |
| 同次微调，双向推理 | 56.87% | 55.02% |
| 两次微调，双向概率均值 | 56.51% | 54.60% |
| 双种子均值与词法等权 | 63.95% | 65.90% |

两组分别净增 10 和 9 条。两个随机留组可能重叠，微小组合收益还需要重复。每次微调与预测约 64–70 秒，本机 RTX 4060，API ¥0。该样本规模优先保留词法候选。进一步训练需先比较 1201 冠军固定轮数重拟合和一次双向 DeBERTa cross-encoder。11 月 30 日的双向 cross-encoder 五折平均曾达到搜索验证 81.49%，执行约 17 分钟。结构和折间平均的收益还未拆开，当前证据不足以默认投入五折。留组测试若出现可重复的组合优势，再考虑多种子或学习权重。

通用合成策略已允许低复杂度概率平均，要求比较相对最强成员净改对的样本。学习融合权重时采用训练折外概率。该策略把组合当作普通候选，由规定指标验收，组合内的所有成员随候选一起冻结。

### 冻结盲测与预算

另一有标签训练文件预先划为 432/144/144，训练与验证可用，最后一份在冻结后计分。相同两候选配额从原课程入口跑，新旧费用均 ¥0.002222。旧版选直方图提升，搜索验证和冻结留出 macro F1 为 0.5999/0.5370。新版选 CatBoost 与 ExtraTrees，分别为 0.6126/0.5954。144 行配对 bootstrap 的差异区间约为 −0.0112 到 +0.1221。复推仅挂载包内必需文件、无标签输入与 Python 运行环境。在同一隔离环境确认训练文件、两个 checkout、工作目录及历史预测均不可见。两套包各 144 行的列、ID、顺序和预测均一致。

真实 Flash 限额探针用合成既有账目模拟靠近 ¥19。4 个并发 worker 只发送 1 笔真实请求，其他 3 笔在请求在途时被拒。模拟丢回执后重试亦被拒。探针实际 ¥0.000015，账本最高敞口 ¥18.999915。课程使用每百万输入 ¥1、输出 ¥4。含盲测两臂及服务器轻量入口，本轮开发共结算 **¥0.277010**，其余训练和回放 ¥0。

本机 `run_result/20261201-4d6ae1f_升级验收/` 保存盲测证据归档、严格复推回执、A6000 轻量入口账单和逐折对照。

## 复验

在项目根目录用 WSL Bash，仍使用项目已有的 Python 与 API 配置。

```bash
source "$PWD/run_result/1201_prompts/本地开发环境.sh"
trial=$(mktemp -d "$SUPERAGENT_RUNS/1201-recheck.XXXXXXXX")
archive="$PWD/run_result/20261201-21268ce_SuperAgent_course_results.tar.gz"

python core/examples/audit_pair_recipe.py \
  --train-csv data/final_project_tasks/headlines_ctr_clean/train.csv \
  --fields headline_A headline_B --target label_pairwise
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
python core/examples/audit_tabular_ensembles.py --spec adapter/configs/course/coupon.json \
  --source-dir data/final_project_tasks/in_vehicle_coupon_recommendation --trust-pickle --threads 4
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python core/examples/audit_pair_generalization.py \
  --train-csv data/final_project_tasks/headlines_ctr_clean/train.csv \
  --fields headline_A headline_B --target label_pairwise \
  --local-model "$MODERNBERT_SNAPSHOT"
python core/examples/audit_final_selection.py "$archive" --vote-only --workspace "$trial/vote"
python core/tests/acceptance/replay_refinement_allocation.py "$archive"
python core/examples/audit_archived_soft_voting.py run_result/SuperAgent_Course_Final_Runs_20261130.zip

mkdir "$trial/reference"
git archive 21268ce686d2d253decdc7544eed8f9f7b648563 | tar -x -C "$trial/reference"
python core/tests/acceptance/compare_course_releases.py --reference-repo "$trial/reference" \
  --training-csv ../week11-coding-agent/student/projects/lab4_deliver/data/train.csv \
  --ignore-column sample_id --target label --workspace "$trial/blind"
python core/tests/acceptance/course_budget_probe.py --workspace "$trial/cap"
python -m pytest -q -m 'not llm' core/tests adapter/tests
```

正式运行仍从 `bash adapter/scripts/course_ui.sh --folder "$DATASET" --workspace "$RUN" --core-config core/configs/course_final_19cny.yaml --yes --no-evaluate` 启动，每题使用独立目录。完成再从冻结包推理并由课程评测。下一轮要检验的是训练内分组增益能否转化为新题冻结得分，以及更早给强候选留槽能否提高单位预算内的有效候选数。
