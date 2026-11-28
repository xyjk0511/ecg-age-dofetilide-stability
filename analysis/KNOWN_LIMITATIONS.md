# 已知限制（KNOWN_LIMITATIONS）

本文档记录 `TASK_FINAL.md` 明确列为“不修”的条目：仅涉及防篡改细节、异常中途残留或变异登记器精度，不影响正常单人单次正式运行的计算结果或封存边界。

| 条目 | 问题 | 触发条件 | 为什么正常单人单次运行不受影响 |
|---|---|---|---|
| 复审逐条表第 6 条 | 直接调用 `gate.check_stage_receipt` 时，若有效回执被人为删去整个 `upstream_receipts` 字段仍返回通过 | 手工篡改已提交的 `qt_gate_receipt.json`（删除 `upstream_receipts` 键）并绕过正常流程直接调用核验器 | 正常 CLI 顺序运行（`roster -> qt_gate -> age_inference -> analyze`）总由程序写出完整的 `upstream_receipts`、`run_id`、`input_manifest_sha256` 与 `code_digest`，且 `age_inference`/`analyze` 仍独立校验上游回执存在与同轮身份，不会产生错误分析结果 |
| 复审逐条表第 15 条 | 绘图写入中途出错时，暂存目录 `analyze.staging` 会留下本次已写出的中间 CSV 文件 | 在 `reporting.write_results` 写完 CSV 后、执行 `plot_callbacks` 渲染 PNG 时发生磁盘/绘图 I/O 异常 | 正式输出目录 `analyze/` 在原位原子替换前保持为空且无 `_completion.json`，不会发布半成品；正常环境（Python 3.12.10 + Matplotlib 3.10.8）绘图顺利完成，随后暂存目录即被原子改名为正式目录 |
| 复审逐条表第 17 条与变异抽查（登记器断言精度） | 变异登记器 `test_mutation.py` 仅按 JUnit 失败用例函数名判定 `detected`，同名测试中先触发无关断言失败也会记为检出 | 人为在目标测试函数顶部插入无关的必败断言并运行变异驱动 | 仅影响离线变异登记脚本的判据严谨度，属于测试元工具而非分析主代码；正式管线与回归测试运行不经过该登记判据 |
| 复审逐条表第 17 条与变异抽查（QT 完成检查变异试验） | “去掉年龄入口 QT 完成检查”一项变异试验对应的目标测试同时缺 `roster_receipt`（实为试验无效），且变异驱动对多处匹配文本只替换第一处 | 运行 `test_mutation.py::test_mutation_drop_qt_unlock_check` 离线变异抽查 | 仅影响离线变异证据脚本的覆盖口径；实际主入口 `cli._do_age_inference` 与 `gate.check_qt_unlock` 在有 `roster_receipt` 且无/未解锁 `qt_gate_receipt` 时均严格以 `E_QT_UNLOCK` 拒绝（已由 `test_fix1_qt_pause_does_not_block_ecgcipa` 等端到端测试验证） |

## 收尾 3 轮上限后的剩余问题（作者 2026-11-25 14:30 PST 决定：不修，记为剩余风险）

收尾“复审→修复”已到 3 轮上限，下面两条未修，作者决定不再修，作为剩余风险保留，论文方法部分须如实说明。两条都只在源数据内部不一致时出现。

- **HIGH·A（剩余风险）**：CiPA 某人 P2 只有第 2 天记录，而且这些记录的实际治疗 `TRTA` 与该人 P2 计划治疗冲突（例如计划地尔硫卓、记录是多菲利特）。预注册要求治疗映射冲突时停止该试验；实际四阶段照常退出 0，访视表写出“P2：1 人、0 纳入、1 缺失”。同样的冲突出现在首日时，建名单会正确停止（`11 / E_ROSTER_CONFLICT`）。位置：`analysis/roster.py` 约第 615 行（非首日记录只检查是否属于两种目标药，没核对是否符合该期计划）。主线程推断（未实跑核实）：此人首日缺测，本来就不进完整配对，主估计不受影响；受影响的是逐访视描述表和“应停止而没停”。（已于 2026-11-27 封存修订 B 第 1 轮返工中修复，见 `work/postreg-labelmap/fix1/DONE_FIX1.md`。）
- **MEDIUM·A（剩余风险）**：期号写成 `APERIOD=2.5` 等非整数时，`int(float(v))` 截成 2，凭空多出一个 P2 缺失行。位置：`analysis/roster.py` 约第 622 行。（已于 2026-11-27 封存修订 B 第 1 轮返工中修复，非整数期号现立即报 `E_ROSTER_SCHEMA`。）
- 修法（备查，已实施）：非首日记录也按该人该期计划核对 `TRTA`，冲突即 `E_ROSTER_CONFLICT`；期号只接受整数值（`1`、`2`、`1.0`、`2.0`），其他报 `E_ROSTER_SCHEMA`。


## agy 第 1 轮复审后追加的不修条目（2026-11-26）

- **ECGCIPA 真实对照期标签未核实（审查条目 1，未定级）**：生产规格把对照期写成 `Diltiazem`，真实数据 `TRT01P`/`TRT02P`/`TRTA` 的原始字符串未获得；`build_roster_ecgcipa` 对不在规格期标签内的治疗一律 `E_ROSTER_CONFLICT` 停止（保留现状）。封存后若停在这里，需要作者给出版本化标签字典，不能猜测期标签。已由封存修订 B 处理（见 `phase2/SEAL_AMENDMENT_B_20261127.json`）。
- **清单固定文件名与 spec_copy 冲突不拒（审查条目 7，中/C）**：`inputs.manifest_entry_filenames` 固定 8 个基本文件名（如 `ecgdmmld_clinical.csv`），整理者须按该名准备，示例见 `ENVIRONMENT.md`；`spec_copy.json` 与权威 `analysis/spec.json` 内容冲突（如 `min_complete_subjects: 17`）时绑定仍通过——运行只读权威规格，未见影响数值，列为剩余风险。

## 第 3 轮复审后追加的不修条目（2026-11-26，已达 3 轮上限）

- **两列 `RECORDS` 的记录路径带 `./` 前缀时建名单失败（recheck3，MEDIUM/C）**：两列格式写成 `CvC00001,./raw/<受试者>/CvC00001` 时，归属比较已去掉 `./`，但校验表查找仍用带 `./` 的路径，报 `E_CHECKSUM: './raw/...hea' not in SHA256SUMS` 并停止（`analysis/roster.py:281`、`analysis/cli.py:158`）。逐行格式或不带 `./` 的两列格式正常。这是明确停止，不会静默算错；若真实 `RECORDS` 用了 `./` 前缀，需在运行前按发布者原文核对后再修。
- **目录名大小写不同即判归属冲突（recheck3，LOW/C）**：路径里 `raw` 写成 `RAW` 时，即使 Windows 认为是同一文件，也报 `E_ROSTER_CONFLICT`。两份冻结规格都写小写 `raw`，属规格内的精确匹配要求。

## 登记后第 1 轮修复保留条目（2026-11-27）

- **ECGCIPA 治疗标签区分大小写的严格匹配（不改）**：对 Part 2 首日原始记录，`build_roster_ecgcipa` 先去首尾空白，再要求同组全部 `PARAMCD` 行的 `TRTA` 与该受试者该期 `ADSL` 计划（`TRT01P`/`TRT02P`）完全一致，且计划标签必须区分大小写精确等于规格字符串 `Dofetilide` 或 `Diltiazem`（`analysis/roster.py` 标签判定处）。预注册未给出真实原始字符串；本轮不放松匹配规则。若真实运行在 `roster` 阶段因此触发 `TRIAL_STOP E_ROSTER_CONFLICT: ecgcipa: unmapped treatment ...` 停下，按停止处理并由作者核对发布者字典后给出版本化映射（保留逆序与真正冲突的负对照）。已由封存修订 B 处理（见 `phase2/SEAL_AMENDMENT_B_20261127.json`）。

## 登记后第 2 轮修复操作规程与 D 类定级（2026-11-27）

- **第 3 条（名单分母不符仍可启动 `qt_gate`，以操作规程控制，归 D 类剩余风险）**：
  - **为何不改 `roster`/`qt_gate` 主代码逻辑**：在“已有 216 项冻结测试文件一个字节都不改”且“不得在正式路径设置测试旁路（`docs/GATE_CONTRACT.md`）”的双重约束下，在 `cli.py` 的 `roster`/`qt_gate` 阶段无条件强制冻结分母（ECGDMMLD 22 随机化 / 20 完整配对 / 200 组 / 600 条；ECGCIPA 10 人 5:5 两序列 / 180 组 / 540 条）会与既有 6 个测试文件中的 13 项 `--real` 回归测试直接冲突（详见 `work/postreg-fix1/DONE_FIX.md` 第四节与 `work/postreg-fix2/REVIEW1.md` 第三节）。同时复审已证实：正式 `roster` 阶段内部仅选取三张表的结构列，不存在读取或解析 QT/RR 值的路径。
  - **为什么只看 `roster_receipt.json` 不够**：回执的 `trials` 字段仅汇总总组数、总人数与总记录数；若同一人一条基线记录被挪到窗口点（形成 2 条与 4 条的不平衡组）或 CiPA 两序列变为 10:0，回执仍显示 `20/200/600` 与 `10/180/540`。
  - **强制阶段间操作规程（执行 `roster` 与 `qt_gate --with-qt` 之间）**：
    1. 单独运行 `analysis.cli --real ... --stage roster`，不连跑 `qt_gate`。
    2. 立即运行只读结构核对工具 `python -I -B -X utf8 tools/check_roster_structure.py <stage_work_dir>`（仅读取 `stages/roster_receipt.json` 及回执绑定的 4 张无结局结构 CSV 的结构列，绝不读取任何 QT/RR 或结局列）：
       - 核对 `roster_receipt.json` 运行身份及其绑定的 `randomized_ecgdmmld.csv`、`roster_ecgdmmld.csv`、`randomized_ecgcipa.csv`、`roster_ecgcipa.csv` 摘要（SHA-256）；
       - 核对 `randomized_ecgdmmld.csv` 含 22 名随机化受试者，且 `roster_ecgdmmld.csv` 含 20 人各 2 个目标期（`Dofetilide`/`Placebo`）、每期唯一非空非缺失访视且同一人两个治疗角色实际访视不同、每期 1 个基线（`-0.5`）+ 4 个主窗点（`6.5, 7.0, 7.5, 8.0`）、每点 3 条不同记录、合计 200 组 600 个不同编号（晨间对照 `roster_ecgdmmld_morning.csv` 不计入此分母）；
       - 核对 `randomized_ecgcipa.csv` 与 `roster_ecgcipa.csv` 全部为 Part 2 受试者编号（前缀 `"2"`，见 `analysis/spec.json:99`），按人去重后两个相反序列（`Dofetilide->Diltiazem` 与 `Diltiazem->Dofetilide`）各 5 人，且 `roster_ecgcipa.csv` 含 10 人两期（期号 `1/2` 分别对应访视 `P1/P2` 且与随机化表一致）、每期 9 个规定点（基线 `-1.0, -0.5, 0.0` + 主窗 `2.0, 2.5, 3.5, 4.5, 5.0, 6.0`）、每点 3 条不同记录、合计 180 组 540 个不同编号。
    3. 若工具输出 `FAIL`（退出码非 0）或任一项不符，必须停在 `roster` 并记录偏离，严禁启动 `qt_gate --with-qt`。
    4. 仅当工具输出 `PASS`（退出码 0）并留存核对输出记录后，方可启动 `analysis.cli --real ... --stage qt_gate --with-qt`。
  - **定级（第 4 轮复测更新）**：第 3 轮已修复正常入口 `" NA "` 等带首尾空白/大小写变体缺失记号访视（`analysis/roster.py` 直接以 `E_ROSTER_CONFLICT` 停且不生成回执），并已在 `tools/check_roster_structure.py` 中补齐同一受试者两治疗角色实际访视比对；第 4 轮把该比对改为先按 Unicode NFC 规范化再逐字符比较（NFD `o`+U+0302 与 NFC `U+00F4` 判同），CSV 入口同时将 `VISIT` 列按文本读入使纯数字标签不再被数值推断合并。 工具只按 NFC 后逐字符比较访视名，不判断大小写或同义写法（`P1`/`p1` 仍按不等处理）；`analysis/roster.py` 侧对“同人两期同访视”的强制拦截因与不可改旧测试冲突而停下（见下文）。因此：**只要严格执行上述 4 步规程在 `qt_gate --with-qt` 前运行 `tools/check_roster_structure.py` 并留存记录，已知的逐字符相同及 NFC 规范等价误放行均在接触 QT 前被拦截，剩余风险为操作者跳过工具或人工漏检，归 D 类**；若操作者跳过该工具，单靠 `roster` 阶段本身不会拦截同人两期共用同一访视的情况。

## 登记后第 3 轮修复与已知限制补充（2026-11-27）

- **第 2 条 `analysis/roster.py` 侧（同受试者两治疗期指向同一次实际访视）因旧测试冲突停下**：
  - `analysis/synth.py:71` 默认对 `Dofetilide` 与 `Placebo` 两期均生成 `"VISIT": "P1"`。不改 `synth.py` 直接在 `roster.py` 拦截会导致 11 个既有测试文件中 60 项测试失败、3 项报错；即便同步将 `synth.py:71` 改为 `Dofetilide->"P1"` / `Placebo->"P2"`，仍有 2 项既有不可改旧测试在 `analysis/tests/test_fix1_regressions.py` 必然失败（`test_fix1_item8_dmmld_flow_table_denominators_and_first_fail` 第 330–332 行断言 `sv["n_randomized"].sum() == 3` 与 `test_final_regressions.py` 按访视分行要求互斥；`test_fix1_item20_morning_window_control_and_individual_plot` 第 662 行直接复制 `base_df.iloc[0]` 的 `VISIT="P1"` 构造两期晨间行，导致 `Placebo` 自身主窗 `P2` 与晨间窗 `P1` 冲突）。
  - 依据“已有旧测试文件一个字节都不改”与“禁止在正式路径设测试旁路（`docs/GATE_CONTRACT.md`）”约束，停下 `roster.py` 侧改动；同一受试者两治疗期共用同一实际访视的拦截已落地在阶段间强制只读核对工具 `tools/check_roster_structure.py`（比较 `active` 与 `comparator` 实际访视，相同即 `FAIL`、退出码 1）。
- **第 3 条处理记录（D 类）**：
  - `tools/check_roster_structure.py` 已顺手修好三项：核对两张 CiPA 结构表全部受试者符合 `analysis/spec.json:99` 的 Part 2 前缀规则（`"2"`，出现 Part 1 编号即 `FAIL`）；核对 CiPA 期号 `1/2` 与访视 `P1/P2` 在名单表与随机化表一致（矛盾即 `FAIL`）；回执 `trials` 字段类型不是对象（`dict`，如非空列表）时输出 `STATUS: FAIL` 及字段类型错误（退出码 1），不再抛未捕获 `AttributeError`。
  - **直接调用 `analysis/qtgate.py` / `analysis/summarize.py` 的纵深防御边界（不改，记为已知限制）**：复审第 2 轮发现直接向 `qtgate.subject_qt_pairs` / `summarize.trial_pipeline` 传入缺少 `visit` 列的非空名单时，两函数不会停；保留 `visit` 列但整期置 `pd.NA` 时 `summarize` 会停、`qtgate` 仍解锁；`visit="UNKNOWN"` 时 `qtgate` 停止前已先解析合成 QT/RR 单元（`analysis/qtgate.py:88-109`、`analysis/summarize.py:334-349`）。上述情形仅在绕过 `roster` 阶段直接调用内部函数时可达；正常入口经 `roster` 阶段在前置拦截整期缺失/空白/缺失记号/缺列，下游函数不单独承担“接触 QT 前停止”的保证。


## 第 4 轮复审后追加的不修条目（2026-11-27，登记后收尾）

- **CiPA 结构核对不能证明记录归属真实（D 类边界，不修）**：`tools/check_roster_structure.py` 只核对结构列与摘要；在两名受试者间交换一组三联记录编号、或在随机化表与名单表中一致把 `201` 换成未出现在合成输入中的 `299`（同步更新临时摘要）、或在随机化表追加空受试者编号行，修后与修前均 `PASS`。这些属于已有的 D 类结构核对边界：工具不绑定记录与波形文件、不核实名册外编号是否对应真实数据，仅靠操作规程与发布者清单闸门保证归属。

## 封存修订 B 第 1 轮返工新增已知限制（2026-11-27，D 类不改代码）

- **签发程序未将待运行代码与修订 B 独立登记的 39 文件总摘要做独立比对（Astra 复审 HIGH/D，不改代码）**：`work/run-prep/issue_release.py`（第 365、378 行）仅比对当前代码目录与当轮 `acceptance.json` 的 `code_files` 映射，不将算出的 39 文件总摘要（`code_digest`）与 `phase2/SEAL_AMENDMENT_B_20261127.json` 中独立登记的 `code_digest` 作程序化比对；若代码在步骤 1 之前即被偏离篡改，临时副本测试与验收会取自同一偏离代码。控制方式为运行前人工核对 `issue_release.py` 输出的 `code_digest` 等于修订记录及 `RUN_PLAN.md` 登记值。
- **`analysis/` 下新增未登记的非测试 `.py` 文件不会被放行链拦截（agy 复审第 3 条 MEDIUM/D，不改代码）**：`work/run-prep/issue_release.py`（第 363–379 行）、`analysis/cli.py`（第 54–57 行）与 `analysis/gate.py`（第 587–616 行）均按 `analysis/spec.json["required_code_files"]`（39 项）白名单逐文件计算 SHA-256，不扫描 `analysis/` 磁盘目录中多余的非测试 `.py` 文件（若新增 `analysis/tests/test_*.py` 会被 `analysis.acceptance` 的必需测试精确集合比对拦截）。当前磁盘 `analysis/` 下全部 `.py`/`.json` 文件与白名单差集为空；此为既有白名单放行机制边界，以代码目录只读与运行前目录清点控制。

## 封存修订 B 第 2 轮修复新增已知限制（2026-11-27，D 类不改代码）

- **缺少 `publisher_label_map` 的旧规格下，非首日治疗冲突现在也会停止（Astra 第 2 轮新问题 #2 LOW/D，不改代码）**：第 1 轮返工后，`build_roster_ecgcipa` 与 `extract_randomized_meta` 均会无条件调用 `_validate_cipa_plan_and_adeg_labels`，即使传入不含 `publisher_label_map` 的旧规格，若受试者目标期仅有非首日（`APERDAY != 1`）记录且其 `TRTA` 与该期 `ADSL` 计划冲突，现亦会以 `E_ROSTER_CONFLICT` 停止（与修订前放过非首日冲突的行为不同）。这是有意的保守变化，不放回旧漏洞。
- **`APERIOD` 写成浮点读回等于整数的近整数字符串会被当作整数期号接受（Astra 第 2 轮第 1 轮条目 3 复审意见，D 类不改代码）**：例如 CSV 中将 `APERIOD` 写作 `2.0000000000000001` 这类超出 IEEE-754 双精度有效位、经 `pandas` 读回或 `float()` 转换后等于精确整数 `2.0` 的字符串，在 `_parse_cipa_period`（`analysis/roster.py`）中会被当作整数期号 `2` 接受；该行为修前与修后相同。

## 封存修订 B 第 3 轮修复新增已知限制（2026-11-27，D 类不改代码）

- **规格缺少 `exclude_atpt_values` 时现默认为空列表并继续建名单（Astra 第 3 轮新问题 #2 LOW/D，不改代码）**：`_cipa_adeg_excluded_mask`（`analysis/roster.py`）对缺失的 `exclude_atpt_values` 字段采用 `tspec.get("exclude_atpt_values", [])` 而非抛 `KeyError`，若传入缺该字段的不完整规格，不会排除 `Baseline` 行且会继续建名单；当前封存规格 `analysis/spec.json` 与 `spec_copy.json` 均完整包含该字段（`["Baseline"]`），正常运行不会碰到。
- **直接向 `extract_randomized_meta` 传入分类类型（`category`）`DTYPE` 的 DataFrame 会抛 `TypeError`（Astra 第 3 轮新问题 #3 LOW/C，归 D 类已知限制不改代码）**：`_cipa_adeg_excluded_mask` 对 `DTYPE` 列执行 `.fillna("")` 时，若输入 DataFrame 的 `DTYPE` 为未包含空串类别的 pandas `Categorical` 列，会抛出 `TypeError: Cannot setitem on a Categorical with a new category ()`；常规 CSV 读入路径（`read_clinical_csv`）按文本读入，不触发该异常。

## 封存修订 C 说明（2026-11-28）

- **ECGCIPA 名义时间取自 `ATPT` 文本，见封存修订 C（`phase2/SEAL_AMENDMENT_C_20261128.json`）**：发布者 `adeg.csv` 中 `ATPTN` 为时间点序号（1=`-1 hrs`、2=`-0.5 hrs`、3=`0 hrs`、5=`0.5 hrs`、6=`2 hrs`…，缺 4），名义小时写在 `ATPT` 文本中；`build_roster_ecgcipa` 现对未被排除的 Part 2 首日行严格按 `ATPT` 整串解析名义小时数，并核对 `ATPTN`↔解析小时数一一对应（不合法标签或映射冲突即停止）。
