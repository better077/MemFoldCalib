# 预登记统计分析计划 v3.1.3 — `V2.04` BFVD v3 全库病毒结构扫描（SAP_v3.1.3_V204_prereg.md）

> **状态**：**FINAL PRE-FREEZE（逐条逐字写入 Round-4 自动生效 `GO` 条件 `E1–E10`；与代码及 SHA-256 清单一同推送至 `https://github.com/better077/MemFoldCalib.git`、打签名 tag 并发布 GitHub Release 铸造 Zenodo DOI 后，`V2.04 GO` 自动生效）**  
> **实际冻结数据库**：**BFVD v3（`5,776,417` 条 ColabFold 病毒结构；压缩包 `bfvd_foldseekdb.tar.gz`，`10,441,759,143` 字节，SHA-256 `bdaa674c10b30a9598c349f805b000f1ed18314eed9076e3292be001dafe3a84`）+ 元数据 `bfvd_v3_metadata.tsv.tar.gz`（`240,716,669` 字节，SHA-256 `7e275b35f12f12340df4d665bf75de92ce67e2f9b643933b9af614edf2b9a5f2`）**。  
> **目标期刊**：**Paper A** 主投 ***PLOS Computational Biology*** / ***NAR Genomics & Bioinformatics***（*Genome Biology* 保留作高阶目标，仅在 `V2.04` 强结果 + `MemFoldCalib` 开源可用 + 真实 `Struct-Caliper / Reseek` 对标齐备后评估）。**Paper B**：*Duplornaviricota* 与跨病毒门远缘同源发现。

---

## 1. 十项强制硬门控（逐字吸纳 Round-4 自动生效条件 E1–E10）

### 门控 1（E3 + E7）：版本清单、级联 30% 聚类与 GitHub Release Zenodo DOI
- **E3（聚类，原文条款）**：`target_nr30_cluster` 由 `mmseqs cluster`（级联）或“`linclust` 90% → `cluster` 30%（`-c 0.8`）”生成，映射文件在首次相似性检索前哈希冻结。
- **E7（清单补全，原文条款）**：在 `V2_04_version_manifest.json` 中补入：
  1. 官方发布页校验和核对结果（`S1`：如官方 `bfvd.steineggerlab.workers.dev` 目录未公开发布 SHA-256/MD5，则记录 HTTP `HEAD` 的 `Content-Length / ETag / Last-Modified` 并显式注记“官方无公开哈希”）；
  2. 元数据压缩包哈希（`bfvd_v3_metadata.tsv.tar.gz`）；
  3. 解压主文件哈希（`bfvd / bfvd_ss / bfvd_ca / bfvd_taxonomy / bfvd_mapping`）；
  4. `USalign`、`hhsuite`、`tmbed`、`foldseek`、`mmseqs`、`DaliLite`、`memfoldcalib` 的精确版本；
  5. NCBI Taxonomy、ICTV VMR、`uniprot_sprot.fasta.gz`、宿主捕获细胞库的版本与哈希；
  6. 坐标与逐残基 `pLDDT` 来源包哈希（或候选对拉取时逐文件记录 URL + 字节数 + SHA-256 的不可变归档规则）；
  7. 查询清单、掺入清单、聚类映射的哈希；
  8. `MemFoldCalib` 的 **GitHub Release 版本 DOI**（**Zenodo 仅在 GitHub Release 发布时铸造 DOI**，仅打 tag 不会触发）。

### 门控 2（E10）：同来源对称与元数据报告后冻结查询清单
- 主查询 100% 取自 BFVD v3 自身（统一 ColabFold 来源）。
- **E10（元数据报告）**：在 tag 前报告 `bfvd_v3_metadata.tsv` 的 `model` 取值分布、`plddt` 分布、`ictv_id` 与宿主缺失率、*Duplornaviricota* / dsRNA 条目数，并据此冻结哈希 `V2_04_query_manifest.csv`。

### 门控 3（E1 + E2 + R2/R4）：形状约束 GPD、不可检验层与双轨真实诱饵
- **E1（GPD 形状约束，原文条款）**：拟合得到 `c_shape < 0` 时，改用 `c_shape = 0`（指数尾）重新拟合，并以该拟合计算 `p_gpd`。任何 `p_gpd` 不得低于 `p_floor = tail_frac × exp(−(s_max_decoy − u)/scale_exp) × 10⁻³`，其中 `s_max_decoy` 为 `Decoy_Fit` 最大得分。**禁止出现数值下限 `1e-300`。**
- **E2（ECDF 回退层，原文条款）**：触发 ECDF 回退的（拓扑 × 长度箱）分层，若 `m × p_floor / rank > q_target`，则宣布为“不可检验层”，该层不进入发现列表，并在 Methods 与结果中报告其功效为零。
- **离散感知验证**：`u = p98`（小池 `<30` 超阈时依次回退 `p95/p90`），200× `U(-0.5, 0.5)` 微扰离散感知 KS 检验（通过：`KS_p_med >= 0.05` 且 `p=1e-2` 经验/名义比 ∈ `[0.33, 3.0]`；否则触发 ECDF 回退并执行 E2）。
- **理论 `E/N_db` 检验（R4）**：在 `x ∈ {1e-2, 1e-3, 1e-4}` 核验 `P(p_fs <= x)/x ∈ [0.33, 3.0]`。
- **双轨真实非同源诱饵**：轨道 1（跨 Realm 且 5 层无共享注释）与轨道 2（同 Realm 跨科且 5 层无共享注释），`q = max(q_cross_realm, q_within_realm)`；**拓扑不一致配对（R2）**：取两端对应层 `max(p_q, p_t)`；控制 `basemsa` 与 `loganmsa` 深度协变量（分层或敏感性报告）。

### 门控 4：两阶段 `pLDDT` 核验与检验族精确定义
- **阶段 4a（全库预筛）**：利用 `bfvd_v3_metadata.tsv` 执行 `plddt >= 70.0` AND 核实后的 ColabFold `model` 过滤；**检验族精确定义为“通过 4a 的查询 × 通过 4a 的靶标 `nr30` 簇代表”**。
- **阶段 4b（候选比对区逐残基确认）**：候选对归档完整 PDB/CIF 并逐文件哈希，核验比对区间 `[qstart..qend]` 与 `[tstart..tend]` 两端 `mean_pLDDT_aligned >= 70.0`。

### 门控 5：强制宿主基因捕获 / AMG 过滤
- 反向检索冻结细胞参考库（`uniprot_sprot.fasta.gz` / AFDB Swiss-Prot，同参数比较 **E 值**）；若任一端细胞最佳 E 值 ≤ 与病毒伙伴的 E 值，打标 `Host_Capture_AMG` 并排除出“病毒共同祖先”证据池。

### 门控 6（E8 + 覆盖率修正）：全长 GPU `tmbed`、`q<=0.01` 后分层与区间覆盖率
- **E8（`tmbed` 规格，原文条款）**：统一固定 **RTX A4000 GPU（`--use-gpu --no-cpu-fallback --batch-size 500`，离线 `HF_HOME`）**，并与 Part I 重算一致；在 **`V2_04_00c`** 上对**全长（`pdb_full`）**序列重做 Part I B1 表使校准与部署一致；在 BFVD v3 生产中，**`tmbed` 只对 `q <= 0.01` 的候选对涉及的蛋白计算（先 BH，后按 `tmbed max(f1, f2)` 分 `Tier-A/B`）**。
- **阈值措辞修正（E8/B2）**：`thr_TM = 0.50` **按过半原则预先指定，Part I 数据对 `0.50` 与 `0.70` 两个取值均已见**（绝不称“零窥视”）；`0.70` 作敏感性报告。
- **覆盖率修正**：统一使用**较短链上比对区间覆盖的残基比例**（`(qend-qstart+1)/qlen` 若 `qlen <= tlen` 否则 `(tend-tstart+1)/tlen`）`>= 0.60`，消除空位列膨胀。

### 门控 7（E5）：掺入清单冻结与真实 BH 接受边界召回率
- **E5（原文条款）**：掺入清单（≥10 个超家族、≥50 对，每对注明真值来源）与 Tier-B 校准掺入（用同一 ColabFold 管线重新预测的已知细胞膜蛋白同源对）在 tag 前冻结并哈希。召回率定义为：掺入阳性嵌在真实检验族中，**使用真实数据 BH 得到的接受边界 `p*`**，召回率 = `p <= p*` 的掺入阳性比例。不得在掺入集内单独做 BH。若 Tier-B 暂无 ColabFold 重预测同源对，明确声明 Tier-B 功效未知且阴性不得解读为“不存在”。

### 门控 8（E4）：去冗余 6 重接受标准与完整序列谱库
1. `Tier-A q <= 0.01`（`Tier-B q <= 0.001`）且校准后 `E <= 1e-4`；
2. 满足 **RBH** 或互落对方同 ICTV 科 `nr30` 簇 **Top-5**；
3. **无偏第二结构引擎**：统一 `US-align`（`(topology × length_bin)` 匹配 `Decoy_Fit` 99 分位阈值，禁动态切换 DALI；DALI 仅作最终候选核验）**AND** **E4（序列谱规格，原文条款）**：被搜索的库为 **`BFVD v3` 全部序列加 `uniprot_sprot` 加（如有）UniRef30**，三者的版本与哈希冻结；对查询蛋白用该库建立 3 轮 profile，再评分目标序列，**要求目标序列包含在该库内**；阈值 `bits >= 30` 且 `E <= 1e-3`（OR ≥3 个结构等价催化/功能关键残基完全保守）；
4. `>= 2` 个独立 `target_nr30_cluster`（OR 单簇满足 `q <= 1e-4` + `US-align p <= 1e-3` + 序列谱强支持）；
5. `Host_Capture_AMG == False` 且两端 `mean_pLDDT_aligned >= 70.0`；
6. 零文本注释名过滤。

### 门控 9（E6）：固定全部 Foldseek 搜索参数与算力估算
- **E6（原文条款）**：固定 `foldseek` 参数（`--alignment-type 2 -s 7.5 -e 1000 --max-seqs 60000` [≥ `5,776,417` 的 `1% = 57,764`] `--exhaustive-search 0 --threads 32`，注：若目标仅限于 `nr30` 代表集且耗时可行则设为 `--exhaustive-search 1` 并冻结实际值），诱饵与真实查询严格使用完全同一套参数，并在掺入集上定量测出预过滤灵敏度损失。
- **算力估算（40 核 / 188 GiB RAM / RTX A4000）**：预过滤 `--max-seqs 60000` 下约 2,000 条 dsRNA 查询对 `nr30` 代表库预计 15–45 分钟；`q <= 0.01` 候选蛋白 `tmbed`（RTX A4000）预计 <5 分钟；`BFVD v3 + Swiss-Prot` 3 轮 `MMseqs2` profile 预计 ~10–20 分钟。

### 门控 10（E5 + E9）：公平库规模基线与三档占比报告
- 以实际 **`BFVD v3`（5,776,417）** 运行得到的真实 E 值对比社区现实基线（`E < 1e-3 + cov_short >= 0.50 + prob >= 0.50`）。
- 按 **1%、0.1%、真实占比** 三档同时报告；Paper A 主终点以真实库规模结果为准。采用查询/靶标聚类配对检验（固定 FP 预算下召回差值 `>= +10 pp` 且 `P < 0.01`，或 FP 减少 `>= 50%` 且召回损失 `<= 10 pp`）。

---

## 2. 干跑报告修正备忘（E9）与学术措辞红线（C1–C8）

- **E9 干跑修正**：
  1. `FP = 0/2,249` 的 95% 上界约为 `1.33e-3`（三法则），在 1% 阳性占比下等效 FDR 上界接近 **50%**，故 **Part I 干跑不能证明 `FDR <= 1%`**，FDR 验证只能依赖 BFVD v3 内部 ≥10⁶ 规模诱饵；
  2. `V2_04_00c` 已将 `Wilson CI` 替换为 **1,000× 蛋白节点整簇自助法 95% CI**；
  3. 明确披露 `0.1%` 占比下召回差值 `5.37 - 2.43 = +2.94 pp` **未达 `+10 pp` 预设标准**（`1.0%` 下 `13.17 - 2.43 = +10.74 pp` 刚过）；
  4. 全部文档中旧版 `"351k"` 统一替换为 **`BFVD v3: 5,776,417`**。
- **C1–C8 措辞红线**：禁称“定律 / 彻底证伪 / 不可替代 / 零窥视”；不将 `DALI Z >= 2` 宽松下限作主论据；`Native E/N_db` 限定在所测 `p` 处；`REMOTE_2TM` 取消加粗仅作示例；`WITHIN` 不用于断言序列 vs 结构；`R3` `REMOTE_1TM` 注明“保守下界”。
