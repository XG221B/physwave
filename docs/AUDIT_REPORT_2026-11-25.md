# PhysWave 投稿材料独立定量审计

2026-11-25。审查结论为**暂缓提交**。模拟、临床预测评分和多项基因统计量可以复现。真实队列基线计数、部分图文对应关系、统计解释、软件胶囊和已生成的投稿 PDF 有可定位的问题。本报告针对审计时磁盘上的版本。

## CRITICAL / BLOCKING

### 计数、样本口径与检验

| 位置与稿件表述 | 独立核对结果及所需更正 |
|---|---|
| [表 S3，第 74–77 行](D:/physwave_paper/manuscript/supplementary.tex:74)、[图 6b，第 60–69 行](D:/physwave_paper/figures/make_fig6_crossplatform.py:60)、正文第 82、96、110、122、129 行列出 411/450、873/900、783/900、867/900 个 Wilcoxon 检验 | 从各队列的原始基线 CSV 按基因去重，Visium 为 **137/150**，CosMx 为 **291/300**，Xenium 为 **261/300**，Stereo-seq 为 **289/300**。对应比例仍是 91.33%、97.00%、87.00%、96.33%。同一基因只做一次 Wilcoxon，随后和三个半径的 Moran 结果合并，汇总代码计了三次。Moran 的基因×半径分母成立。图 6b 的硬编码数与汇总 JSON 相符，二者继承了同一错误。[检验实现](D:/physwave_paper/scripts/python_baselines.py:808) · [重复计数处](D:/physwave_paper/scripts/python_baselines.py:934) |
| [附信第 25 行](D:/physwave_paper/submission_ncs/Cover_Letter_NCS.tex:25)及正文第 82、96、122、134 行将实际队列的高调用率解释为假发现，或以零发现证明校准 | 实际队列没有逐基因真值。上述百分比是入选基因中 BH 显著的比例。Wilcoxon 检验表达分布差异，PhysWave 检验空间结构，两者目标和基因集合不同。假阳性率须引用真值已知的模拟。 |
| [摘要](D:/physwave_paper/manuscript/main.tex:36)、正文第 96、122、129、184 行、附信第 26 行把 789,732 都描述为分析观测 | 输入和为 25,293 + 678,815 + 52,909 + 32,715 = **789,732**。Xenium 的零文库网格含 **302** 个细胞，主分析正库网格覆盖 **678,513** 个细胞。按该入口口径，四队列合计 **789,430**，各波长仍有几何资格筛选。保留 789,732 须标“输入”。[网格筛选](D:/physwave_paper/scripts/run_phase3_multiplatform.py:155) |
| [AD 队列与通用像素标定](D:/physwave_paper/manuscript/main.tex:184) | 六张切片的输入和实际分析均为 **25,293** 个 in_tissue=1 的点。Noise 为 99、72、59、6、0、9，共 **245**。排除 Noise 为 **25,048**。22,795 不符合任一口径。原研究排除了这 245 个组织缺损或折叠点，本项目保留并将 Noise 纳入层别设计，应披露这一差异。0.38195 µm/px 只适用于 1_1，其余每片分别标定，六片范围 **0.374997614–0.382381634 µm/px**。现有分析的六片网格间距为 84.775–84.919 µm。[项目制备](D:/physwave_paper/scripts/run_gse220442_analysis.py:116) · [原研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC9773466/) |
| [统计报告第 9、16 行](D:/physwave_paper/submission_ncs/Nature_Reporting_Summary_Draft.md:9)写每个单位均为独立患者或供体，并描述统一的排除程序 | Visium 为 6 名供体，Xenium 为 12 名患者，Stereo-seq 为 6 张切片，CosMx 为 **24 个 FOV 组成的 6 个空间块**，其供体身份未验证。CosMx 按表达标志推断疾病标签，检验相同表达标志还存在循环性；该队列只支持描述性分析。单细胞平台还按网格文库总量筛选；波长资格按连通分量和波长计算。项目支持的随机截距模型没有在这四个主要结果中作为次分析展示。 |
| [基线 JSON 第 1186 行](D:/physwave_paper/results/phase3_baselines_summary.json:1186)声称双侧精确检验最小 p 为 0.0476 或 0.00108，且 BH 按 900 次联合检验后不可能显著 | 对完整的平衡双侧设计，标签互补产生相同绝对统计量，正确精确下限为 **2/20 = 0.10** 或 **2/924 = 0.0021645022**。基线函数在穷举后依然使用 (b+1)/(M+1)，完整有效分配下其实际下限为 **3/21 = 0.14285714** 或 **3/925 = 0.00324324**。主 PhysWave 精确函数正确，两者应分别说明。Moran 的 BH 在每个半径内跨基因计算。6v6 的 BH 能否显著取决于 p 值的排序和数量。[基线加一](D:/physwave_paper/scripts/python_baselines.py:372) · [半径内 BH](D:/physwave_paper/scripts/python_baselines.py:463) |

### 模拟和方法

| 位置与稿件表述 | 独立核对结果及所需更正 |
|---|---|
| [正文第 68 行](D:/physwave_paper/manuscript/main.tex:68)、[代码清单第 24–25 行](D:/physwave_paper/submission_ncs/Nature_Code_Submission_Checklist.md:24)的 “plus a 1,000-cohort HF-nugget ablation” | 主基准确为 3,000 + 4,800 = **7,800**。**HF-nugget 用 6 个条件 × 200 = 1,200 个队列**；其中涉及 5 类机制，同一组分条件的两种噪声设置共享计数。**1,000** 属于另一项 NB excess 消融。两项消融按原主基准的种子流重用队列，不应加到独立队列总数。主脚本生成 null、scenarios、demo 和 CPU 结果，两个消融各有入口。[HF 条件](D:/physwave_paper/scripts/run_nugget_debias_ablation.py:33) |
| [正文第 65 行](D:/physwave_paper/manuscript/main.tex:65)的 “390/390” 与 “zero-overhead” | 按现行四个参数化测试逐次拦截 CSR 块乘，原始/HF 两边均得到 **90、120、123、123**，共 **456/456**。增加的稀疏块乘为零；额外的滤波累加、投影等仍有工作量。3.33×10⁻¹⁶ 和 3.19×10⁻¹⁶ 在单元测试夹具中复现。消融多切片夹具对应的两个最大变化为 6.66×10⁻¹⁶ 和 9.99×10⁻¹⁶，2.09×10⁻³⁰ 是能量比。两类夹具应标明。[计数测试](D:/physwave_paper/tests/test_nugget_debias.py:52) |
| [正文第 65、154 行](D:/physwave_paper/manuscript/main.tex:65)分别用 ℓ≥4h 和 ℓ≥2 max(h, footprint) 说明分辨率 | 实现使用后一个阈值及分量跨度。Xenium 150/50 = 3，AD 最短波长与间距之比约 2.95；4h 并非实际运行的普遍条件。此外 Λ 是特征值的 Gershgorin 上界，不能直接称为实测 Nyquist 上限。[资格判断](D:/physwave_paper/src/physwave/scales.py:121) |
| [正文第 68 行](D:/physwave_paper/manuscript/main.tex:68)和摘要概括为已校准的患者级误差控制 | 表 S1 评估**连续潜变量、原始调整能量、每队列一个预指定基因**。它不能直接验证 NB 下的 p=2 工具在全部阈值和端点的校准。20v20 随机化在 α=0.10 时为 **122/1,000 = 12.2%，Wilson 95% CI 10.315%–14.374%**。EB 在 5v5、10v10 的三个申报阈值上均偏保守。另一个 NB 消融中，p=2 严格零假设下能量端点为 **4.79%**，生物边界端点为 **6.125%**。这是有限模拟结果，不能推出一般性失控或普遍校准。 |
| [正文第 70 行](D:/physwave_paper/manuscript/main.tex:70)的 “99.25% for … E_tot and … Moran” | 对应 NB 记录中，未调整总能量为 **99.25%**，未调整 Moran 为 **99.75%**。该设置的 0%、5%、15% 组分输入误差不改变这两个未调整参照值。 |
| [正文第 70 行](D:/physwave_paper/manuscript/main.tex:70)的 “variance inflation … 1.67× to 2.52×” 和 “optimal” | JSON 的字段度量**标准差比**，为 **1.665581、2.515227**。对应方差比为 **2.774159、6.326367**。p=2 在比较过的两个幂次中有较高的微尺度 TPR，证据限于指定设置。 |
| [正文第 72 行](D:/physwave_paper/manuscript/main.tex:72)将 AUROC 0.935 配给 p=2 边界端点 | p=2 的 AUROC 为 **0.9340625 → 0.934**。原始边界端点为 **0.934609375 → 0.935**。p=2 的 AUPRC **0.91455677 → 0.915**、实际 FDR **3.15833%**、TPR **45.625%** 均正确。原始全局能量 TPR 为 **6.50%**，p=2 全局能量为 **4.375%**。 |
| [附信第 25 行](D:/physwave_paper/submission_ncs/Cover_Letter_NCS.tex:25)比较 “99.9% localization accuracy vs. 0.4% acquisition-edge control” | **99.875%** 衡量受影响基因的方向和位置归属，**0.375%** 衡量采集边缘对照通过 BH 的 TPR。二者指标不同。原始模拟中采集边缘对照的对应归属率为 **0%**，AUROC 为 **0.5103125**。 |
| [正文第 63、70、72、136 行](D:/physwave_paper/manuscript/main.tex:70)及 [图 2](D:/physwave_paper/figures/make_fig2_simulations.py:102)混用端点 | 图 2c 的 10v10 PhysWave 是原始能量 **60.25%**，2d 是原始边界 **46.00%**，2e 是原始能量 **7.75%/9.625%/22.125%**。p=2 的 **29.625%** 与 **4.00%/5.25%** 应指向图 S1。p=2 的 15% 噪声未包含在其消融中。第 63 行的 **9.75%** 来自全局置换期望 excess，图 S1 的 **9.625%** 来自先去组分的 residual excess；两个数字各自成立，指向同一结果的图引会误导。 |
| [摘要与方法第 164 行](D:/physwave_paper/manuscript/main.tex:164)、附信第 24 行声称消除 NB 均值–方差混杂 | 常方差白噪声下的期望抵消已验证。有空间异方差时剩余偏差可直接读出。例如强均值移动时，40 µm 与 90 µm 的 p=2 组间噪声偏差分别为 **0.000448835、0.000130944**。模拟使用已知暴露归一化；真实数据使用测得文库量。不能将这些结果写为对任意异方差、任意暴露的免疫性。 |
| [方法第 172 行](D:/physwave_paper/manuscript/main.tex:172)称小图和 exact 模式都用 distance-4K coloring；[图 1a](D:/physwave_paper/figures/make_fig1_schematic.py:56)写 “Zero MC” | 主 section 调用的 bank_geometry 在默认 n≤32 时取稠密单位阵，较大的精确分支用分块坐标向量，auto 大于 256 时可用随机草图。另一个 geometry_traces 函数的相应分支才使用 4K 着色。公式可精确，输入公式的随机迹估计有抽样误差。常用库默认 probes=48，几个真实队列显式传入 96。[实现](D:/physwave_paper/src/physwave/moments.py:67) |

### 真实结果的推断、单位和图形

| 位置与稿件表述 | 独立核对结果及所需更正 |
|---|---|
| [正文第 84、91 行](D:/physwave_paper/manuscript/main.tex:84)写 “completely orthogonal”“106 mean-invariant spatially remodeled genes” | 将三个波长中最小的未校正 EB p 与 PB p 比较，确有 **106** 个只过空间名义阈值，**11** 个两边均过，**230** 个只过 PB 阈值。AD 主能量各波长最小 BH q 为 **0.7545834**，边界最小为 **0.9305509**。PB p≥0.05 没有检验均值等效。ρ=−0.0120204、p=0.5470513 是弱秩相关，不能证明数学正交或消除混杂。将基因表述为探索性候选，注明选最小 p 的步骤。[交叉比较](D:/physwave_paper/scripts/ad_crosscheck_and_enrichment.py:32) |
| [正文第 86 行](D:/physwave_paper/manuscript/main.tex:86)的 “six … 51.1–72.4%” 与第 122、129 行的跨平台 “median … 13.7–72.4%” | 1,400 µm 时 Stress/HeatShock 为 **16.8623%**，六通路完整范围 **16.86%–72.41%**。图 6a 的 Visium 六通路中位数为 **59.3833%**，其余三个平台的粗尺度基因中位数为 13.7411%、16.5557%、17.0489%。图中四条曲线端点范围应为 **13.74%–59.38%**。72.41% 只属于兴奋性突触通路。层别、NMF 和细胞类型是不同的调整基，未解释能量也含噪声。四个队列支持所观察到的尺度趋势，无法确立“普适定律”。[绘图聚合](D:/physwave_paper/figures/make_fig6_crossplatform.py:31) |
| [正文第 96、98、100 行](D:/physwave_paper/manuscript/main.tex:96)、摘要和附信的临床预测与边界归因 | GEO 完整系列为 **44 例，25 pCR、19 RD**。项目按元数据顺序在每组取前 6 例。5,001 是共有生物学基因数，2,000 是主分析选取数。全四标志物面板在 pCR 为 **2/6**，RD 为 **5/6**；代表图 P103 和 P105 都只测了 EPCAM。边界据表达上四分位生成，未经独立组织病理界面标注。在四标志物子集，PLVAP、DPYD、ZNF683 的最小边界 EB p 分别为 **0.10310、0.09808、0.13151**。六组 LOPO 的实际 AUC 可复现，但检验的是各模型对随机标签的表现，未检验相对 PB 的增量改善。Holm 校正后六组均为 **0.2337662**。结果适合描述为该子集中的数值改善。[子集选取](D:/physwave_paper/scripts/stage_additional_cohorts.py:647) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE348499) |
| [正文第 112、117 行](D:/physwave_paper/manuscript/main.tex:112)、摘要、附信的 22 个 FDR 发现 | 在每个波长的 2,000 个基因内分别做 BH，得到 **13、7、7** 个，去重并集为 **22**。若将 6,000 个基因×波长共同做 BH，为 **23 对、19 个基因**；按精确跨波长 omnibus 检验再做基因级 BH，为 **0/2,000**。这三种检验族回答不同的问题。“22”必须限定为逐尺度显著集的并集。真实均值等效性和因果归属均未检验。PGAM2 对应的是带人同源注释的 AMEX60DD052945，另一个不同 feature 也带 PGAM2 注释，应保留稳定 ID。[绘图截名](D:/physwave_paper/figures/make_fig5_stereoseq_regen.py:18) |
| [正文第 112 行](D:/physwave_paper/manuscript/main.tex:112)的 “monotonically … across all 2,000 genes” | 三个基因中位数 **0.625041%、2.600688%、16.555698%** 单调。逐基因检查为 **1,999/2,000**；NOL4L（AMEX60DD027213）依次为 **3.4000%、2.4254%、14.5224%**。Stereo-seq 的坐标物理单位是制备时的假设，所以跨技术的绝对微米尺度比较也需保留此条件。 |
| [正文第 124 行](D:/physwave_paper/manuscript/main.tex:124)、图 6c 将最低相关归因于改变网格间距 | 细尺度比较同时把网格 **30→50 µm**、分析波长 **100→150 µm**，ρ=**0.2100475**。250 和 600 µm 波长固定，ρ=**0.3034001、0.3887560**。0.958–0.991 的组分敏感性来自另一队列 Xenium。三对比较均应标明来源及变化的参数。 |
| [正文第 72 行](D:/physwave_paper/manuscript/main.tex:72)、[代码清单第 18 行](D:/physwave_paper/submission_ncs/Nature_Code_Submission_Checklist.md:18)、[图 2f](D:/physwave_paper/figures/make_fig2_simulations.py:170)的 264 MB 与 15.7 GB | **264,273,920 bytes = 264.273920 MB = 252.03125 MiB**。正文 264 MB 本身正确；图中除以 2²⁰，而轴及图例标 MB，应标 MiB 或改除数。内存 **16,858,472,448 bytes = 16.858472448 GB = 15.70067596 GiB**，清单 15.7 GB 应写 15.7 GiB。数据清单 AD 下载记录的 mb=451.397 和 0.476 也按 MiB 算；对应十进制 MB 为 473.324 和 0.499。[数据清单](D:/physwave_paper/results/dataset_manifest.json:1486) |
| [摘要](D:/physwave_paper/manuscript/main.tex:36)、正文第 124、184 行的全流程或全部平台内存保证 | 三个单细胞队列的 PhysWave 工作进程有高水位记录；AD 的对应历史高水位未存档。本次从 H5AD 复跑 AD，在序列化前记录到的进程高水位为 517,009,408 bytes（0.48150 GiB）；此测量未覆盖完整写盘。模拟整个进程树已有 **1,150,431,232 bytes = 1.07142 GiB**，Xenium 基线也超过 1 GiB。因此“低于 1 GiB”只可用于明确测过的进程与流程。Xenium 主流程的 **0.87905884 GiB < 0.88 GiB** 本身正确。 |
| [图 1d，第 183–194 行](D:/physwave_paper/figures/make_fig1_schematic.py:183)将 Celina、SPADE 的 CPU 能力打 × | 8×6 的 48 个格子是人工填写的定性判断，JSON 中无逐格实测依据，也未定义 CPU 能力阈值。SPADE 原文报告在 Intel Core i5 上运行；独立比较在单 CPU 核上运行过 Celina。若 CPU 指能运行，两个 × 都错误；若指性能，需要给出任务、规模和阈值。标题写 2024–2026，实际含 2021 年 SPARK-X、2023 年 nnSVG。[SPADE 原始论文](https://academic.oup.com/nar/article/52/21/e101/7848848) · [单核比较](https://pmc.ncbi.nlm.nih.gov/articles/PMC13112436/) |
| [正文第 43 行](D:/physwave_paper/manuscript/main.tex:43)将 DESpace 与 DESpace2 一并描述为检验条件×空间域交互 | DESpace 的原始检验比较空间聚类间表达，可联合建模多份生物学重复；DESpace2 的目标才是跨实验条件的域交互。原始 SPADE 还估计基因特异长度尺度，不能把“每基因一个尺度”误读为所有基因共用一个固定尺度。[DESpace](https://academic.oup.com/bioinformatics/article/40/2/btae027/7577855) · [DESpace2](https://academic.oup.com/bioinformatics/article/42/Supplement_2/btag450/8767263) · [SPADE](https://academic.oup.com/nar/article/52/21/e101/7848848) |

### 投稿文件与复现声明

| 位置与稿件表述 | 独立核对结果及所需更正 |
|---|---|
| [主文编译日志](D:/physwave_paper/manuscript/main.log:500)、[附信日志](D:/physwave_paper/submission_ncs/Cover_Letter_NCS.log:252)、[补充日志](D:/physwave_paper/manuscript/supplementary.log:406) | 主文 **11** 个 TeX 错误，其中 10 个 Missing $ inserted 和 1 个数学模式错误，指向源码第 82、184–185、187–188、190–191 行；反引号不能保护 TeX 下划线。附信第 25 行有 **1** 个未定义的 **\\text** 命令。补充无 TeX 错误，但 S2、S3 分别溢出 **92.09637 pt、110.8577 pt**。直接检查 PDF 坐标，主文第 18、19 页有文字越出纸张右侧，补充第 2 页有列越界。投稿目录的两份 PDF 与这些产物逐字节相同。 |
| [正文摘要注释](D:/physwave_paper/manuscript/main.tex:35)、[bioRxiv 元数据第 9 行](D:/physwave_paper/submission_ncs/bioRxiv_Preprint_Metadata.md:9)的 “179 words” 和 “150–200” | 两处摘要按空格分词、连字符词不拆均为 **201 词**，排版后的正文与元数据文字一致。按任务给定的 200 词上限超 1 词；期刊官网 **Article 的现行上限是 150 词**，同一口径下须删至少 **51 词**。项目内投稿指南第 10 行也写错了期刊要求。[期刊 Article 格式](https://www.nature.com/natcomputsci/content) |
| [代码清单第 10–25 行](D:/physwave_paper/submission_ncs/Nature_Code_Submission_Checklist.md:10)、[附信第 29 行](D:/physwave_paper/submission_ncs/Cover_Letter_NCS.tex:29)写 “Code Ocean-ready”、固定依赖和启动脚本 | 胶囊目录只有 Dockerfile，缺所称的固定版 requirements.txt 和 run_reproduce.sh。Dockerfile 基于 Linux，默认 CMD 运行的消融脚本导入 run_sim_benchmark，后者顶层导入 Windows 专有 winreg；默认路径会在 Linux 失败。Dockerfile 未复制 results，消融输出入口也未创建该目录。实际安装使用宽松版本约束，真实多平台脚本还依赖 orjson。若以胶囊自身为构建上下文，COPY 的项目源码也不在其中。此项按源码依赖判断，未把容器描述为已执行通过。[Dockerfile](D:/physwave_paper/submission_ncs/CodeOcean_Capsule_Ready/Dockerfile:1) · [winreg](D:/physwave_paper/scripts/run_sim_benchmark.py:17) |
| [代码清单第 21–25 行](D:/physwave_paper/submission_ncs/Nature_Code_Submission_Checklist.md:21)写 “65 tests … <10s” 和 “install time <30s” | 指定 Python 环境实测 **65 passed、0 failed、1 warning、13.52 s**。机器负载会影响时间。<30 s 安装缺乏可复核的新环境计时。主基准历史用时 297.14 s 支持约 5 min；HF 消融本次内存复跑为 12.2 s，约 14 s 的数量级合理。 |
| [正文第 190、193 行](D:/physwave_paper/manuscript/main.tex:190)、[报告摘要第 20、28–29 行](D:/physwave_paper/submission_ncs/Nature_Reporting_Summary_Draft.md:20)写已公开发布、已核实全部结果与 DOI | GitHub 和 Zenodo 仍是占位符；项目元数据声明 MIT，但本地项目根目录没有独立 LICENSE 文件。Holm 的本地审计凭据为 **JSTOR:4615733**。22 个本地 VERIFIED 标志不能证明每条生物学解释、软件声明或外部发布状态。动物研究的伦理许可、人体材料的原始研究审批、作者身份、利益关系、未一稿多投等须分别由来源或作者确认；通用 IRB 断言不能由 JSON 核验。 |
| [AD 交叉结果生成器](D:/physwave_paper/scripts/ad_crosscheck_and_enrichment.py:39)与[交叉结果文件](D:/physwave_paper/results/ad_gse220442_crosscheck.json) | 在 21 个 results JSON 中，该文件含 **2,558** 个裸 NaN，严格 JSON 解析失败。代码搜索 log2fc 等列名，未匹配真实的 **logFC_pseudobulk**，所以 merged_scatter 的 2,512 个 pb_fc 均缺失，而原始 CSV 有数值。正文列出的这五个上调基因的方向已用 CSV 独立核实。严格 JSON 应使用 null，并正确读取效应列。 |
| [代码清单第 30 行](D:/physwave_paper/submission_ncs/Nature_Code_Submission_Checklist.md:30)写全部经 data_router.py 下载 | 四个队列的 35 个下载文件可逐一核对，但 CosMx 制备脚本直接调用自己的 download_file；其余下载入口也存在后备路径。可陈述“经项目制备脚本下载并记录 SHA-256”。[CosMx 下载](D:/physwave_paper/scripts/stage_additional_cohorts.py:316) |
| [方法第 157–161 行](D:/physwave_paper/manuscript/main.tex:157)声称数值实现对任意 β 精确不变 | 理想全列空间投影的恒等式成立。实现保留奇异值大于 10⁻¹⁰ 倍最大奇异值的方向；若设计含被截断的非零方向，数值恒等式只保证对保留子空间成立。将数学命题、数值秩阈值和夹具实测误差分开陈述即可。[数值秩处理](D:/physwave_paper/src/physwave/composition.py:79) |

## MINOR / POLISH

- [正文第 96 行](D:/physwave_paper/manuscript/main.tex:96)的 SMARCA4 p=0.00216 需标“单波长”。150 和 400 µm 的单波长及细–粗对比均为 2/924，跨波长 omnibus 为 **4/924 = 0.004329**。同段其余若干基因报的是 omnibus。分开标注即可保留相应数字。
- [图 4c](D:/physwave_paper/figures/make_fig4_xenium_tnbc.py:83)的十根柱代表 **10 个基因–波长组合、9 个不同基因**，ANXA3 出现两次。组分敏感性是**六个标志物组**，共有面板实际使用 **13 个基因**，图 4c 和图 6c 的 “6-marker” 容易被读成六个基因。[图 6c](D:/physwave_paper/figures/make_fig6_crossplatform.py:90)
- [图 4d](D:/physwave_paper/figures/make_fig4_xenium_tnbc.py:106)和[图 5d](D:/physwave_paper/figures/make_fig5_stereoseq_regen.py:122)每张图各取 **512** 个网格，色值是经过对数变换的网格表达量。图 4d 的青色空心标记标示入选的 collar 网格。图注宜交代抽样和界面识别方式。
- [表 S2](D:/physwave_paper/manuscript/supplementary.tex:50)的后两种方法没有边界定位端点。其 7.50% 和 0.50% 是在边界重分布场景下各自原生检验的 TPR。“Boundary D∂ TPR”作为整列标题易误解。严格零假设列是全 12 基因的能量端点均值，替代情形的比例是 4 个目标基因先取平均再跨队列平均。图 S1 的查询应显式筛选 energy，目前同名通道按记录顺序返回首条。[图 S1 查询](D:/physwave_paper/figures/make_figs1_nugget_ablation.py:24)
- [表 S3](D:/physwave_paper/manuscript/supplementary.tex:72)可标出各算法统计单位与基因选择。Visium 空间基线只用 150 个高变基因，其他三个用 300 个，主模型用 1,500–2,512 个。Wilcoxon 的实际入模观测数分别为 Visium 25,293、CosMx 30,000、Xenium 60,000、Stereo-seq 52,909。后两队列的运行入口覆盖了默认上限。[实际调用](D:/physwave_paper/scripts/run_phase3_baselines.py:457)2,512 个 AD 基因的筛选还强制纳入通路基因，不能笼统声称每个都通过同一表达频率筛选。[AD 基因选择](D:/physwave_paper/scripts/run_gse220442_analysis.py:103)
- [正文第 84 行](D:/physwave_paper/manuscript/main.tex:84)所报 Spearman 在计算前将两个 p 值截到至少 10⁻¹²；不截断得到 ρ=−0.01202457、p=0.54691355。两种算法在正文精度下都得到 −0.012 和 0.547。
- [正文第 110 行](D:/physwave_paper/manuscript/main.tex:110)的 4,307 个调用可复现。基线实现是以 Poisson 权重做 IRLS、以 Pearson 离散度缩放并收缩的 Wald 近似。宜标为 **quasi-Poisson/NB-style approximation**，不能使读者误以为运行了 DESeq2、edgeR 或完整 NB 似然拟合。[实现](D:/physwave_paper/scripts/python_baselines.py:708)
- [正文第 136 行](D:/physwave_paper/manuscript/main.tex:136)应点明 3v3 的精确双侧 p 下限是 0.10，即便效应再大也无法跨过 0.05。EB 和精确检验有不同的推断条件。
- [稿件与附信作者栏](D:/physwave_paper/submission_ncs/Cover_Letter_NCS.tex:43)及[预印本清单](D:/physwave_paper/submission_ncs/bioRxiv_Preprint_Metadata.md:13)还有作者、联系信息和投稿日期占位符；后者没有计入清单所说的四个占位符。NCS Article 格式还要求无标题引言，稿件第 40 行保留了 Introduction 标题。[期刊格式](https://www.nature.com/natcomputsci/content)
- [基线 JSON 的 PhysWave 文件清单](D:/physwave_paper/results/phase3_baselines_summary.json:1029)是运行时快照。Xenium 的 available 仍为 false，实际已有三份结果；CosMx 和 Stereo-seq 的 available 为 true，旁边却写尚无文件。图 6b 还读取了此 JSON 而未使用其内容。若随稿发布作当前索引，应更新或注明快照时间。
- [代码清单第 17 行](D:/physwave_paper/submission_ncs/Nature_Code_Submission_Checklist.md:17)把 matplotlib、seaborn 和 pytest 并列为核心依赖；项目将前两者放入 viz，pytest 放入 dev。随机种子 20261124 为基准运行所选，库函数默认 seed 和 draws 因 API 而异。

## VERIFIED PASS

- **独立统计复算。** 从四个队列的患者／切片端点重新计算组间效应、EB t 与 p、精确双侧 p、BH q 及细–粗对比。另对各组标签穷举复算跨尺度最大绝对 t 的 omnibus p。共核对 **58,096 行**波长／细–粗结果，含 Xenium 的四标志物子集。前述六个统计字段的最大绝对差均小于 5×10⁻¹⁰，omnibus p 与存档一致。
- **从表达数据回算。** AD 六张已制备 H5AD 的 **45,216** 行切片–基因–尺度记录和 **18** 条通路–波长记录可复现。三个单细胞平台从各自分片 H5AD 重建网格和指定端点，逐项比较能量、组分、去噪、迹以及适用的边界量。CosMx 主分析及网格敏感性共 **54,000 行**，Stereo-seq **36,000 行**，Xenium 主分析及组分敏感性 **144,000 行**。数值比较使用相对容差 10⁻⁹、绝对容差 10⁻¹⁰。
- **基线与模拟。** 从原始计数层重新汇总四个队列的 pseudobulk，复算全部 **53,188** 个队列–基因行的 eBayes p、log₂FC 和适用的近似 GLM p。主基准 3,000 个严格零假设及 4,800 个替代队列已重新生成，重算校准汇总、252 条替代条件结果及其 Monte Carlo 标准误；均与存档相符。NB excess 的 **42** 条汇总及 HF-nugget 的 **50** 条端点、**36** 条噪声诊断连同夹具均复现。模拟按项目实现重放，Wilson、倍数、单位和相关等另行独立复算。
- **来源和软件。** 清单中四个队列的 **35/35** 份下载文件，各文件字节数和 SHA-256 均通过，总大小 **3,765,552,329 bytes**。这些散列验证本地文件与清单的一致性。Python 3.13.14 及报告所列 numpy 2.5.3、scipy 1.18.1、anndata 0.13.4、pandas 3.0.6、statsmodels 0.15.0、scikit-learn 1.9.1 与环境一致。测试使用项目虚拟环境，禁用字节码和 pytest 缓存，**65/65 通过**，唯一警告来自 anyio 使用即将移除的 pytest 接口。
- **图与引用。** **7/7** 个图 PDF 均可解析且各为一页。依次在内存重跑全部绘图脚本，按相同尺寸以 72 dpi 渲染，七幅图的像素逐一相同。正文 23 处 cite 命令含 28 次引用，去重为 **20** 个键。20/20 均在 BibTeX 中，且审计状态为 VERIFIED。全库 22 条，含 2 条正文未引文献；21 条 DOI 书目与在线元数据核对，Holm 1979 的作者、期刊、卷期和页码有独立书目记录。TESSERA 的出版形态为 bioRxiv 预印本。三个最终 LaTeX 日志均未见未定义引用键或交叉引用的告警。命令和版面错误见上文。[Holm 原文](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf)
- **核验边界。** 真值已知的模拟可核对 FPR。观察性数据只能核实输入、运算和统计输出；组织学真值、未标注的供体关系、疾病机制、未来患者的预测性能，以及作者的利益／伦理声明须另有证据。历史耗时和 RSS 是该次运行的记录。公开发布、干净 Linux 胶囊执行和所有外部方法的全量性能基准缺少已完成的验证。

### 数值复核明细

**表 S1。** 15 个 FPR 和 30 个 Wilson 区间端点均通过逐项校验。下表按独立二项计数复算，单位为 %。正式表按一位小数显示。正文 20v20 下限的未舍入值是 4.9549663%，写 4.95% 正确。

| 方法 | 5v5 计数及区间 | 10v10 计数及区间 | 20v20 计数及区间 |
|---|---|---|---|
| PhysWave | 51/1000；3.9001–6.6435 | 53/1000；4.0747–6.8675 | 63/1000；4.9550–7.9795 |
| PhysWave_EB | 33/1000；2.3593–4.5981 | 32/1000；2.2757–4.4825 | 50/1000；3.8130–6.5314 |
| Patient_MultiRadius_Moran | 46/1000；3.4662–6.0812 | 57/1000；4.4253–7.3137 | 55/1000；4.2497–7.0908 |
| Pseudobulk_MeanDE | 43/1000；3.2079–5.7419 | 55/1000；4.2497–7.0908 | 52/1000；3.9873–6.7556 |
| Naive_PseudoReplicated | 258/1000；23.1844–28.6008 | 219/1000；19.4469–24.5682 | 260/1000；23.3769–28.8068 |

**表 S2。** 六行共有 57 个数值，按十进制四舍五入逐格通过；包括所有百分比、六个微尺度 AUROC，以及可定义的定位率。表内横线对应缺乏定位端点。实际检验为每队列 12 个基因内按端点 BH。p=2 微尺度 TPR 与 Moran 的比为 29.625/12 = 2.46875，与 PB 的比为 29.625/0.25 = 118.5。

| 表 S2 的方法 | 零假设 % | 均值 0.5 / 1.25 % | 组分 0% / 5% | 微尺度 TPR % / AUROC | 40 µm 定位 % | 边界情景 TPR % / 定位 % |
|---|---|---|---|---|---|---|
| 原始调整能量 | 5.17 | 29.75 / 95.13 | 7.75 / 9.63 | 60.25 / 0.961 | 97.50 | 46.00 / 99.88 |
| Residual excess | 4.96 | 5.38 / 5.75 | 5.63 / 5.25 | 9.63 / 0.784 | 80.63 | 46.13 / 99.88 |
| HF p=2 | 4.79 | 5.13 / 5.13 | 4.00 / 5.25 | 29.63 / 0.885 | 92.38 | 45.63 / 99.88 |
| HF p=4 | 4.88 | 4.38 / 5.00 | 5.00 / 4.75 | 10.88 / 0.770 | 81.13 | 45.38 / 99.88 |
| Moran | 4.83 | 5.25 / 6.00 | 5.63 / 6.50 | 12.00 / 0.850 | 75.50 | 7.50 / — |
| Pseudobulk | 4.88 | 97.88 / 100.00 | 21.13 / 21.13 | 0.25 / 0.515 | — | 0.50 / — |

**表 S3。** 下表是核对后的口径。“Moran t”按基因×半径计数，“PW”是逐尺度 EB BH 的基因并集。RSS 取原始字节除以 2³⁰。

| 队列 | 输入数 | 保留点或正库网格覆盖细胞 | Wilcoxon | Moran t | PB eBayes | PW | wall s | peak RSS |
|---|---|---|---|---|---|---|---|---|
| Visium | 25,293 | 25,293 | 137/150 | 0/450 | 689/22,864 | 0/2,512 | 未存档 | 未存档 |
| Xenium | 678,815 | 678,513 | 261/300 | 0/900 | 18/5,001 | 0/2,000 | 252.554988 | 943,882,240 B / 0.87905884 GiB |
| Stereo-seq | 52,909 | 52,909 | 289/300 | 2/900 | 9,086/18,804 | 22/2,000 | 85.081038 | 601,579,520 B / 0.56026459 GiB |
| CosMx | 32,715 | 32,715 | 291/300 | 6/900 | 1,246/6,519 | 0/1,500 | 16.546251 | 380,530,688 B / 0.35439682 GiB |

**表 S4。** 从存档的患者输入矩阵重新做折内筛选、标准化和模型拟合。924 种平衡标签按 462 个互补对计数。6 组 × 12 个留出评分与存档逐个相同。AUC 可由 6×6=36 个异类患者对直接验算。

| 模型 | 留一患者 AUC | 精确单侧 p | Holm p |
|---|---|---|---|
| spatial_k10 | 29/36 = 0.805556 | 50/924 = 0.05411255 | 0.23376623 |
| spatial_k20 | 29/36 = 0.805556 | 42/924 = 0.04545455 | 0.23376623 |
| pseudobulk_k10 | 27/36 = 0.750000 | 98/924 = 0.10606061 | 0.23376623 |
| pseudobulk_k20 | 26/36 = 0.722222 | 92/924 = 0.09956710 | 0.23376623 |
| combined_k10 | 30/36 = 0.833333 | 36/924 = 0.03896104 | 0.23376623 |
| combined_k20 | 30/36 = 0.833333 | 40/924 = 0.04329004 | 0.23376623 |

**AD 点名基因。** 每行注明使用的空间检验。pPB 和效应来自原始 pseudobulk CSV。空间列中正 t 表示 AD 的相应端点高于对照。

| 基因 | 空间检验（µm） | EB t | EB p | 尺度内或对比内 q | pPB | PB log₂FC |
|---|---|---|---|---|---|---|
| CHI3L1 | 能量，600 | -0.923013 | 0.39871027 | 0.75458343 | 2.2907672e-27 | +2.148405 |
| SERPINA3 | 能量，1400 | +0.900708 | 0.40955659 | 0.84155517 | 1.3906051e-22 | +1.938839 |
| C1QA | 能量，600 | +1.548629 | 0.18266528 | 0.75458343 | 1.3816697e-14 | +1.525992 |
| TREM2 | 能量，600 | +0.808439 | 0.45587559 | 0.75946199 | 2.9204405e-09 | +1.176652 |
| GFAP | 能量，250 | +1.175632 | 0.29309658 | 0.75927774 | 2.0285847e-05 | +0.844782 |
| ITM2B | 能量，1400 | -5.409256 | 0.0030425243 | 0.83063353 | 0.84539203 | -0.038653 |
| APOE | 能量，1400 | +4.628245 | 0.0058867257 | 0.83063353 | 0.18185102 | +0.264643 |
| APP | 能量，1400 | +3.815742 | 0.012744966 | 0.83063353 | 0.47630659 | +0.141184 |
| PTGDS | 能量，250 | +3.834237 | 0.012394685 | 0.75927774 | 0.44244013 | -0.152250 |
| MT-ATP8 | 能量，1400 | -6.083320 | 0.0018191201 | 0.83063353 | 0.99464266 | -0.001331 |
| HSP90AA1 | 细–粗，250−1400 | +5.045351 | 0.0040918915 | 0.75767453 | 0.34521086 | +0.187105 |
| NEFL | 细–粗，250−1400 | +4.307826 | 0.0078813351 | 0.75767453 | 0.20144887 | -0.253214 |
| CYP46A1 | 边界，600 | +3.545244 | 0.015361234 | 0.98594343 | 0.44620728 | -0.150996 |
| HEPACAM | 边界，250 | +3.418912 | 0.017125679 | 0.97647999 | 0.69437576 | -0.077886 |
| YWHAE | 细–粗，250−1400 | +4.101979 | 0.0095895354 | 0.75767453 | 0.52976024 | +0.124556 |

**Xenium 点名基因。** 列出最小 EB p 对应波长，使同一基因的单波长、omnibus 和细–粗 p 可以区分。基因排序与显著性须保持端点一致。

| 基因 | 端点 | µm | EB t | EB p | 同波长精确 p | omnibus 精确 p | 细–粗精确 p |
|---|---|---|---|---|---|---|---|
| HDAC2 | energy | 150 | +3.726113 | 0.0034248495 | 0.0021645022 | 0.0021645022 | 0.0086580087 |
| ANXA3 | energy | 400 | +3.487720 | 0.0052360631 | 0.0021645022 | 0.0021645022 | 0.010822511 |
| PRMT1 | energy | 150 | +3.468152 | 0.0053625964 | 0.0021645022 | 0.0021645022 | 0.0021645022 |
| ICOSLG | energy | 150 | +3.334144 | 0.0067843283 | 0.0086580087 | 0.0086580087 | 0.32467532 |
| TNFRSF10B | energy | 150 | +3.237948 | 0.0080381434 | 0.010822511 | 0.010822511 | 0.012987013 |
| RIPK1 | energy | 150 | +2.683803 | 0.021494184 | 0.0021645022 | 0.0021645022 | 0.0021645022 |
| GBP5 | energy | 150 | +1.505132 | 0.16083533 | 0.0021645022 | 0.0021645022 | 0.0021645022 |
| SMARCA4 | energy | 400 | +3.178558 | 0.0090027803 | 0.0021645022 | 0.0043290043 | 0.0021645022 |
| PLVAP | boundary | 1000 | -3.263223 | 0.007679287 | 0.0064935065 | 0.0064935065 | 0.25974026 |
| DPYD | boundary | 150 | -3.018944 | 0.011754764 | 0.0064935065 | 0.015151515 | 0.0021645022 |
| ZNF683 | boundary | 400 | -2.693225 | 0.021042825 | 0.021645022 | 0.043290043 | 0.11255411 |

**Stereo-seq 点名基因。** 每个 q 的校正族为同一波长的 2,000 个基因，最后一列为 2,000 个细–粗比较。

| 基因 | feature ID | 150 µm t / q | 400 µm t / q | 1000 µm t / q | 细–粗 q |
|---|---|---|---|---|---|
| PIDD1 | AMEX60DD004419 | +39.74933 / 0.00019160691 | +25.33027 / 0.0022795464 | +7.51658 / 0.092939896 | 0.0026233969 |
| PGAM2 注释 | AMEX60DD052945 | +16.11228 / 0.010839104 | +14.06735 / 0.015762611 | +8.71117 / 0.059679606 | 0.088062665 |
| DIRAS2 | AMEX60DD042966 | -2.00294 / 0.4061915 | -14.85699 / 0.015762611 | -1.99800 / 0.50310295 | 0.44773375 |
| CDC42 | AMEX60DD052092 | -6.38008 / 0.10388805 | -8.39529 / 0.057551449 | -11.33994 / 0.034881576 | 0.24629686 |
| HBG2 | AMEX60DD028125 | -11.74212 / 0.036898656 | -9.05113 / 0.054598231 | -11.14187 / 0.034881576 | 0.21522424 |

**CPU 记录。** 四种规模各有三个新进程。以下两项耗时的中位数与 RSS 的最大值均从 12 条单次记录复算。14 个物理核，20 个逻辑线程；扩展性试验使用单工作进程、单 BLAS 线程。

| 节点 | 预处理 s | 滤波和矩 s | RSS MB | RSS MiB |
|---|---|---|---|---|
| 1,000 | 0.07684 | 0.35629 | 175.603712 | 167.46875 |
| 4,000 | 0.26840 | 1.35193 | 182.071296 | 173.63672 |
| 15,000 | 2.41924 | 6.45751 | 202.334208 | 192.96094 |
| 50,000 | 7.26302 | 19.85336 | 264.273920 | 252.03125 |

### 版本定位

| 审查文件 | SHA-256 |
|---|---|
| main.tex | e22d8897c968a070dda247bf0a624e4ee0b38cff256d9fa8da69225591d7436d |
| supplementary.tex | 221f32c5faee59523239ef0acd780dda5f38414f222a8f49f647900fdbf93e03 |
| Cover_Letter_NCS.tex | 409a198c3e5f2bda4bd99455e17a4455f92c2669e7e957611058d283ecaf915c |
| bioRxiv_Preprint_Metadata.md | 6b078b229389242bfb5f23351b4d7d27923a08ca8a6c88c5f57f20f831f563ff |
| Nature_Code_Submission_Checklist.md | 53a6d784821714d7df4c3bbbe5e9460de8d1f10ac1d78b23e6c27d52c9fb59d5 |
| Nature_Reporting_Summary_Draft.md | 3c22250eeb69cd9c6314797755da29fc1c6348b2b67fbbb46bd34d2e1f6a1fef |
