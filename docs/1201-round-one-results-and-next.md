# SuperAgent 正式第一轮与下一版对照

首轮冻结运行提交为 `40298bf658efbb924ed03b4ac8b1e42592d66a5b`。两道题均用原课程入口，无人值守退出。封存标签只用于该版本的冻结结果评估和判断是否继续既定研发。课程方排名待评。

| 任务 | 冻结搜索验证 Accuracy | 封存 Test Accuracy | 已结算 / 含预留敞口 | 输入 / 输出 token | 墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 标题 | 756 / 940，80.43% | 2,491 / 3,232，77.07% | ¥6.814977 / ¥6.814977 | 2,013,685 / 1,200,323 | 3h55m24s |
| 优惠券 | 1,579 / 2,030，77.78% | 1,975 / 2,537，77.85% | ¥18.083210 / ¥18.704136 | 7,355,538 / 2,681,918 | 2h15m43s |

两道题均低于 80%。标题在验证平台期退出，优惠券在预算预警后退出，返回码均为 0。标题与优惠券的 3,232 和 2,537 行冻结预测在独立断网环境中均逐字节复推一致。原始两套冻结包、完整日志和课程报告在本机 `run_result/20261201-40298bf_SuperAgent_course_results.tar.gz`。归档 SHA-256 为 `77644d79bedd269a7f605cfcb3b599e51603a09302ba4d28cbf8803920c6f29d`，本机校验了全部 1,651 个成员。

## 候选和选模

- 标题从开跑起约 22 秒拿到首份有效预测，约 1h22m 刷新到最终最好。搜索完成了 41 个候选，30 个成功，30 份不同验证预测。第 19 步选中的候选结合 DeBERTa 交叉编码和逐文本预测，在完成后约 2h33m 保持最佳。成功脚本中有 21 个提及 DeBERTa、7 个提及 Qwen3，脚本提及数用于判断搜索覆盖。选模前几名来自不同分支。此题更值得优先验证强表征与不同错误模式，增加细微变体的收益有限。
- 优惠券约 17 秒产出首份有效预测，约 2h10m 得到最终最好。120 个候选中 106 个成功，98 份不同的完整验证预测。前 12 个来自同一个分支，最终选的是多个基模型的折外 logistic stacking。成功脚本有 102 个提及 CatBoost、88 个提及 LightGBM，无 TabICL。既有搜索集中于有效的树模型分支，另给数据规模适宜的非树方法一个可执行的早期比较。
- 交付层在两题均选单个候选脚本。脚本内部可以保有多个模型。新一轮研发只依据训练分组和搜索验证证据，成绩变化由另行冻结的正式产物确定。

## 训练内小实验

**标题。** 两个匹配的留组中，每组用 5,000 条训练，连接同一文本对象的比较都留在一侧。DeBERTa 双向推理相对同一模型正向推理，多答对 45 和 145 条。训练时随机交换配对顺序的效果一正一负。另用同一切分比较冻结 Qwen 语义差分。词法模型答对 1,117/1,667 和 1,122/1,663。两种表示等权组合答对 **1,172 和 1,167**，净增 55 和 45 条。按文本组进行配对 bootstrap，两组增益区间分别为 **+1.10 至 +5.53** 和 **+0.46 至 +5.03** 个百分点。不重叠五折复核中，词法、语义、组合分别答对 **5,574、5,659、5,818 / 8,301**，组合在每折都有净增，合计提高 **2.94 个百分点**。源模型为 [Qwen3-Embedding-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)。

语义与词法组合已接入早期候选。触发条件是二元分类、两个同角色文本字段有足够重复对象，以及 GPU 和校验通过的本地快照可用。候选冻结自己的编码器、词表、概率模型和标签映射。训练内两候选原入口验收的搜索验证从 **61.67% 到 70.49%**，新候选在约 91 秒的 Core 运行内完成，API ¥0，冻结包隔离重载的 128 行逐字节一致。若更多同类任务上的组留出无净增，移回可选位置。

**优惠券。** 在同一组分割的三折中，CatBoost 与 ExtraTrees 等权为 **6,153/8,117（75.80%）**。TabICLv2 单体为 6,065，替代 ExtraTrees 做 CatBoost 等权仍为 6,153。将 TabICL 放入训练折外 logistic stacking，比三树 stack 多答对 18 条，比简单树等权少 2 条。五轮微调进一步提高 TabICL 单体至 6,093，和 CatBoost 相加得到 6,151。类别 CTR 对照的两种树组合为 6,087 和 6,074，叶节点近邻组合为 6,109。现有树组合继续作为便宜首轮对照。缓存经过验证且运行留有余量时，Agent 可用 CPU 单独比较表格预训练方法。若实际运行进一步表明该候选挤走更强试验，再降低其派发优先级。来源见 [TabICLv2 官方实现](https://github.com/soda-inria/tabicl) 和 [CatBoost 类别交互参数](https://catboost.ai/docs/en/references/training-parameters/ctr)。

另用无课程数据的合成表格题验收新入口。两个开局候选都完成训练及独立重载，表格预训练候选和基线均为 79/128，Agent 保留基线。该次真实 API 用量复算为 **¥0.245559**。另一小型盲测用于确认新增训练隔离不影响正式入口，重跑参考和升级两臂各 **¥0.002216**。本阶段总开发调用费用 **¥0.249991**。

## 课程安全边界

审核第一轮的 161 个候选脚本，未发现直接读取封存标签或从网络取数据的路径。第一轮课程适配器将标签文件和候选输入分开，候选使用旧执行器共享宿主目录。下一版课程入口保留现有树搜索和计费，并使用系统层的最小挂载隔离。训练和离线复推各有输入视图，模型编写仍由现有 API 网关完成。新 GPU 映射按设备 UUID 和实际设备节点绑定，在服务器上复验了实际 CUDA 初始化，兼容系统工具链已有符号链接。

## 复验命令

在源码根目录加载项目 Python 环境。下列开发命令只使用允许的训练文件。预训练路径用本地快照或检查点，服务器作业的准备后训练文件同样可以用于表格对照。

```bash
source "$PWD/run_result/1201_prompts/本地开发环境.sh"
HF_HUB_OFFLINE=1 python core/examples/audit_pair_generalization.py \
  --train-csv data/final_project_tasks/headlines_ctr_clean/train.csv \
  --fields headline_A headline_B --target label_pairwise --local-model "$QWEN_EMBEDDING_SNAPSHOT" \
  --max-fit-rows 5000 --frozen-embedding --disjoint-folds --splits 5
HF_HUB_OFFLINE=1 python core/examples/audit_pair_generalization.py \
  --train-csv data/final_project_tasks/headlines_ctr_clean/train.csv \
  --fields headline_A headline_B --target label_pairwise --local-model "$DEBERTA_SNAPSHOT" \
  --max-fit-rows 5000 --batch-size 24 --swap-ablation
HF_HUB_OFFLINE=1 python core/examples/audit_tabular_pretrained.py \
  --train "$PREPARED_TABULAR_TRAIN" --target label --ignore-column id \
  --checkpoint "$TABICL_CHECKPOINT" --device cpu --stacking
python core/examples/audit_tabular_pretrained.py \
  --train "$PREPARED_TABULAR_TRAIN" --target label --ignore-column id \
  --device cpu --leaf-neighbors --categorical-interactions
python -m pytest -q -m 'not llm' core/tests adapter/tests
```

正式入口继续用每题独立 workspace 和 `--no-evaluate`。课程作业把 ¥20 写为每道评估题上限，并要求指定测试集仅在最后评分时使用。第二轮独立计费与再次评测权限需要明确。若有第二轮，须先冻结同一 SHA，将官方测试保持封存到可独立核对预测文件和复推结果以后。
