# READ-KG 论文进度与待办路线图

> 单一事实源。每完成一项把 `[ ]` 改成 `[x]`。owner 标注：**[你]** 需你做/决定 · **[我]** 我能起草/执行 · **[both]** 协作。
> 最后更新：2026-06-12

---

## 0. 一句话现状

方法 §3 首稿已全部写完（§3.0–3.4），所有核心实验数字已从服务器取回并核实，摘要到 v0.3。
现在主要在「方法逐句审 + 写实验章节」，并等 Qwen 跨-reader 结果决定冲 main 还是 Findings。

---

## A. 已完成 ✅

- [x] 通读全代码库，理清两阶段方法（检索侧 gate / 阅读侧三视图+聚合）
- [x] 故事线定稿：检索好≠答案好 → 同证据换组织救 37% → 四步方法；双端贡献都保留
- [x] 服务器只读取数，建主数字表（官方口径 F1+Hit）
- [x] 解决并锁定：主对比、SC 消融、检索器对照、Stage-A flat 消融、motivation 统计、占位符 [N]/[X]/[Y]
- [x] SubgraphRAG 基线定（CWQ 复现 47.38/56.95、WebQSP 原文 70.57/86.61）
- [x] 摘要 v0.3（数字全实、CWQ 限定、方法句拆分）
- [x] 方法 §3.0 总览 / §3.1 结构化分析 / §3.2 结构引导检索 / §3.3 三视图 / §3.4 答案级聚合 —— 首稿
- [x] running example 定为真实样本 WebQTrn-3744，并核到真实 analysis JSON
- [x] Fig 1（Iran/Iraq）+ Fig 2（方法总览）mockup（视觉蓝本，未出正式矢量图）
- [x] 纠正抽取模型认知：CWQ test = Llama-3.1-8B（非 qwen3.5-flash）
- [x] §3 方法首稿 + 两轮诚实性审稿（用户）+ 自查纠正（reader 成本透明、消除泄漏嫌疑、换安全 running example=Kallawaya）
- [x] 摘要 v0.4（诚实性 pass：KG evidence、failure 口径精确、37% 措辞、reader once-per-view、删 same-8B-reader、constraint cues）
- [x] §4 实验首稿 v0.1（主表 + Stage-A/SC/聚合消融 + 组织敏感性分析 + 推理成本；官方/内部口径分开；其他 baseline 与 Qwen 列留占位）
- [x] §2 相关工作首稿 + 9 篇核心引用全部 web 核实（paper/sections/refs.md）：SubgraphRAG/RoG/GNN-RAG/G-Retriever（检索）、ToG/GoG（agentic）、Lost-in-the-Middle/SuRe/Self-Consistency（reader 侧）。SuRe 判定必引（与 candidate-centric 最近）。
- [x] §4 主表 baseline 数字抓取核实（SubgraphRAG Table 3）→ 诚实定位：CWQ 未超微调 reader 方法
- [x] §5 实现细节首稿 + §7 Limitations 首稿。抽取模型全核实：WebQSP 全 Llama-3.1-8B、CWQ val/test Llama-3.1-8B / train 混合 → "推理全程 8B reader" 卖点成立（§5.2）
- [x] §6 Conclusion 首稿（不依赖未定的跨 reader 结果）
- [x] 跨 reader：Qwen ~13B 弃用（比 8B 还差，reader 质量混淆，不报）→ 改跑 Llama-3.1-70B（同家族隔离规模）；对照 SubgraphRAG+70B = WebQSP 74.70/86.24、CWQ 51.78/57.89

---

## B. 文件都在哪

| 路径 | 内容 |
|---|---|
| `paper/sections/00_abstract.md` | 摘要 v0.3 + 占位符 + 禁写条款 |
| `paper/sections/03_method.md` | §3.0–3.4 方法首稿（含每节 TODO 注释） |
| `paper/sections/99_numbers.md` | 全部真实数字（主表、各消融、motivation、Fig1 样例数据） |
| `paper/PROGRESS.md` | 本文件（路线图） |
| `~/.claude/.../memory/` | 跨对话长期记忆（写作纪律、项目事实、数字快照、用户画像） |
| `/tmp/sshgo.exp` | 服务器只读访问包装（密码你持有） |

---

## C. 已锁定的决策

- [x] 故事线（三段）· 双端贡献 · 统一线索（一份分析贯穿检索/组织/打分）
- [x] 主表口径 = 官方 F1 + Hit(any-match)，对齐 SubgraphRAG
- [x] 方法 running example = WebQTrn-3744
- [x] Fig 1 = Iran/Iraq（motivation）；Fig 2 = 方法总览
- [x] 记号体系（A_q, S_q, s_ℓ, a_q, R, ...）
- [x] 约束语义瑕疵处理：约束只当检索信号、绝不 claim 满足

---

## D. 待定决策 / 阻塞项 ⚠️

- [ ] **[你] 论文名 [NAME]**（暂用 READ-KG）→ arXiv/Scholar/GitHub 查重确认不撞名
- [ ] **[both] 抽取模型身份**：CWQ test=Llama-3.1-8B、train=qwen+llama 混合；**WebQSP 侧还没核**。若最终全程用同一个 Llama-3.1-8B → 可主打"单 8B 模型、无外部/更大模型"（accessibility 卖点）。决定后写进 §5 + 影响 intro 调子
- [ ] **[你] Qwen ~13B 跨-reader 结果**（正在跑）→ 决定冲 EMNLP/ACL main 还是 Findings。需要：完整系统+flat 基线 官方 F1/Hit（两数据集）；确切模型 ID
- [ ] **[你] 目标会议**：EMNLP/ACL(main/Findings) vs AAAI vs NAACL → 决定模板、页数、ddl
- [ ] **[both] 摘要 scorer 措辞**：是否把"双重支撑(KG+plan)"提前到摘要（+5 词）
- [ ] **[你] §3.3 视图命名脚注**：是否加 code名↔论文名 对照脚注（我倾向加，复现友好）

---

## E. 剩余工作（按写作顺序，详细）

### Phase 1 — 方法定稿（当前）
- [ ] **[你]** 逐句审 §3.1 / §3.2 / §3.3 / §3.4
- [ ] **[me]** 据反馈修订；加视图命名脚注（若你同意）
- [ ] **[me]** §3.4 learned-scorer 最终措辞与你确认一致

### Phase 2 — 实验 §4（数字已齐，可立即写）
- [ ] **[me]** 主对比表（CWQ/WebQSP，F1+Hit，vs SubgraphRAG）+ 每数据集结果段 + takeaway 句
- [ ] **[me]** SC 消融表 + 段（结构化视图 vs 重采样，等算力 +4~6 F1）
- [ ] **[me]** 检索器/Stage-A 消融表（old vs question-aware：recall + flat F1 分解 47.38→47.79→52.45）
- [x] **§4 主表 baseline 数字**：从 SubgraphRAG ICLR'25 Table 3 抓取并核实（ToG/RoG/GNN-RAG/G-Retriever，官方 F1/Hit，标注各自 reader）→ 已进 Table 1 + 99_numbers §H。**诚实定位**：CWQ 上未超微调 reader 方法（GNN-RAG 59.4>我们 52.45），claim 限定"固定 frozen reader 下的提升"。
- [ ] **[both]** Stage-A 内部消融（baseline/ddeonly/analysisonly/gate/soft）→ **需补取服务器 retrieve eval 数**
- [ ] **[me]** Scorer 消融表（order/vote/base/learned，同 selector）
- [ ] **[both]** 单视图官方口径指标（现为内部口径，需统一重过官方 eval）→ **服务器任务**
- [ ] **[both]** Qwen 跨-reader 列/表 → **等运行结束**
  - 协议（2026-06-12 定）：换 reader = **重新拟合学习组件**。selector **必须**在 Qwen 的 val 重校准（用 Llama 阈值套 Qwen 是错配、会低估自己且被审稿人抓）；scorer **建议**在 Qwen 的 train 重训（正路，claim="完整方法迁移到新 reader"），或复用 Llama scorer 当"无需重训即迁移"的加分鲁棒性结果（退路）。需 Qwen 的 train+val+test 三视图输出；只有 test 的话至少补 val。基线 = Qwen-flat（不需 scorer/selector）。test 不泄漏，如实写"每 reader 各自在其 train/val 拟合"。
- [ ] **[both]** [建议] 单-prompt-塞三视角 vs 三视图分开 消融（堵 rebuttal）→ 跑 + 表
- [ ] **[me]** 每张表正文都给一句明确 takeaway（纪律）
- [ ] **[both]** §4/§5 主动报告多视图额外 reader 调用成本（3× inference）+ 同 reader 公平对比说明（诚实披露，别被审稿人抓"用更多 LLM 调用换性能"）；已在 §3.4 Summary 承诺"report the extra inference cost in §5"，§5 要兑现

### Phase 3 — Motivation / 分析（hand-off gap）
- [ ] **[both]** 决定形态：独立分析节 / 并入 intro / 并入 §4
- [ ] **[me]** organization sensitivity 文字（90% 答案在场、37% 救回、oracle +12、分歧 28/19）
- [ ] **[both]** 失败类型分布（多跳/高噪声/多答案）→ view_error_rationale CSV 已有
- [ ] **[both]** [可选] Fig 3：互补性/各视图柱状图

### Phase 4 — 相关工作 §2
- [ ] **[both]** 文献检索：KG-RAG 检索类（SubgraphRAG/RoG/GNN-RAG/G-Retriever…）、agent/loop 类（ToG/GoG…）、证据重排与组织、self-consistency/ensembling、答案聚合
- [ ] **[me]** §2 定位草稿（检索精炼 vs agent-loop vs 我们）
- [ ] **[both] ⚠️ 逐条核实每个引用真实存在**（Scholar/arXiv/ACL Anthology）——绝不编造
- [ ] **[both]** BibTeX 条目收齐

### Phase 5 — 实现细节 §5
- [ ] **[both]** 确认每数据集抽取模型（见 D）
- [ ] **[me]** 超参：检索器（rounds/mix/gate）、reader（temp/freq penalty/K）、scorer、selector
- [ ] **[me]** 数据集/划分/评测协议描述；编码器 gte-large-en-v1.5；训练细节
- [ ] **[me]** 算力/成本（3× reader 调用；成本大概率只能定性）

### Phase 6 — Introduction §1（故事+结果锁死后再写）
- [ ] **[me]** intro 草稿：hook（hand-off gap）→ 既有方法缺口 → 我们的想法（一份分析两端）→ 贡献（≤4 条围绕一个机制）→ 结果预览
- [ ] **[both]** contribution 列表 crisp
- [ ] **[me]** 引用 Fig 1

### Phase 7 — 结论 + Limitations
- [ ] **[me]** 结论段
- [ ] **[me]** Limitations：3× 推理成本、单 reader 家族（除非 Qwen 落地）、约束不硬校验、依赖 LLM 抽取、selector 需 val 调
- [ ] **[both]** Ethics/Broader impact（若会议要求）

### Phase 8 — 摘要终稿
- [ ] **[你]** 定 [NAME]
- [ ] **[me]** 全文术语 1:1 对齐后过一遍每个词
- [ ] **[both]** 压到会议字数限

### Phase 9 — 图表正式版
- [ ] **[both]** Fig 1 矢量 PDF（Iran/Iraq，定稿后）
- [ ] **[both]** Fig 2 矢量 PDF（方法总览）
- [ ] **[me]** 所有表 booktabs（无竖线）；每图表 caption 带 takeaway

### Phase 10 — 命名 / 会议 / 模板
- [ ] **[你]** [NAME] 查重
- [ ] **[你]** 定会议 → ddl/页数/模板
- [ ] **[both]** 官方 Overleaf 模板搭好；页数预算规划

### Phase 11 — 投稿前
- [ ] **[both]** 双盲：去作者名、去"our prior work"、自引不暴露身份
- [ ] **[你]** 匿名代码仓（anonymous.4open.science）
- [ ] **[both]** BibTeX 终稿，全部核实过
- [ ] **[me]** 矢量 PDF 嵌入、字体 OK、所有字 ≥7pt
- [ ] **[both]** 会议复现 checklist
- [ ] **[你] ⚠️ 最高杠杆**：摘要+intro 找英语好的人（导师/师兄）过一遍
- [ ] **[both]** Grammarly/LLM 全文终润
- [ ] **[both]** 页数合规、参考文献格式、附录打包

---

## F. 服务器还要补取的数据（只读）

- [ ] Stage-A 内部消融端到端 + recall（baseline/ddeonly/analysisonly/gate/soft）
- [ ] 单视图官方口径指标（统一协议）
- [ ] Qwen 跨-reader 结果（运行中）
- [ ] 各数据集确切抽取模型 ID
- [ ] [可选] 单-prompt-三视角 消融
- [ ] verify_cached 复现确认（证明可逐字节复现）

---

## G. 贯穿始终的纪律（别忘）

- 不 overclaim：full 对 full、有保证才说 guarantee、+0.3 不写 significant
- 引用逐条核实存在，绝不编造
- 每句话你都要能向审稿人解释
- 禁写条款见 `00_abstract.md` 底部（"复杂问题提升更明显" / "learned scorer is crucial" 都不能写）
- 每张表/图正文里必须有一句 takeaway
