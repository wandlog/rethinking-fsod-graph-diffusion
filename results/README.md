# Archived Experimental Results

本目录保存了全部主实验、标定锁、独立留出集评测、配对 Bootstrap 置信区间以及早期探索性扫参的原始数据文件。为了防止把探索性扫参和封板主结果混淆，目录按用途做了显式隔离。

## 1. 主表与诊断统计 (`tables/`)

| 文件 | 说明 |
| --- | --- |
| [cd_fsod_main.csv](tables/cd_fsod_main.csv) | CD-FSOD 六域逐域 + 均值主表（Steered UPN `A` + DINOv2-L reg，1 / 5 / 10-shot，$\beta=0.50$ vs 图扩散） |
| [cd_fsod_1shot.csv](tables/cd_fsod_1shot.csv) | CD-FSOD 1-shot 逐域明细 |
| [cd_fsod_10shot.csv](tables/cd_fsod_10shot.csv) | CD-FSOD 10-shot 逐域明细（注：Clipart1k `motorbike` 沿用原划分 7 个支持实例） |
| [coco_val2017_holdout.csv](tables/coco_val2017_holdout.csv) | 独立 COCO `val2017` 4,340 张留出集主表（Native UPN / Steered UPN / PF-RPN） |
| [pf_rpn_cd_fsod_5shot_beta175.csv](tables/pf_rpn_cd_fsod_5shot_beta175.csv) | PF-RPN 按源域锁定 $\beta=1.75$ 的 CD-FSOD 5-shot 对照 |
| [pf_rpn_cd_fsod_5shot_beta05_mismatch.csv](tables/pf_rpn_cd_fsod_5shot_beta05_mismatch.csv) | 反例对照：PF-RPN 误用 UPN 的 $\beta=0.50$ 时在 CD-FSOD 5-shot 上的掉点明细 |
| [ablation_5shot_2x2.csv](tables/ablation_5shot_2x2.csv) | CD-FSOD 5-shot 双骨干（`reg` / `noreg`）× 提框配置（`native` / `fusion`）× 评分规则（`graph` / `beta05`）完整消融 |
| [mechanism_deltas.csv](tables/mechanism_deltas.csv) | 逐域 `delta_nAP` / `delta_AP50` / `delta_AP75`（`beta=0.5` 减 `graph`），对应 `figures/mechanism_AP50_AP75.*` |
| [proposal_score_stats.csv](tables/proposal_score_stats.csv) | 六域提框置信度分位数（P10–P90）、前景/背景中位数与前景 AUROC（IoU $\ge 0.50$），对应直方图 |
| [scoring_efficiency.csv](tables/scoring_efficiency.csv) / [scoring_efficiency.json](tables/scoring_efficiency.json) | RTX 4090 上 6 域 × 12 图同步计时的评分后处理延迟与峰值增量显存（不含提框、SAM 2、DINOv2 与余弦计算） |

## 2. 源域标定与独立留出集审计 (`calibration/`)

- [`coco_train_beta500/beta_lock.json`](calibration/coco_train_beta500/beta_lock.json)：仅在 500 张 COCO `train2017` 标定集上锁定的最终指数（`beta_UPN = 0.5`, `beta_PF = 1.75`，`validation_accessed = false`）。
- [`coco_train_beta500/manifest.json`](calibration/coco_train_beta500/manifest.json)：500 张 `train2017` 标定图 ID 清单（seed `20261125`，support seed `17`，与 792 张支持排除列表零交集）。
- [`coco_train_beta500/summary.csv`](calibration/coco_train_beta500/summary.csv)：500 张标定集上 $\beta \in \{0, 0.25, \dots, 3.00\}$ 与图扩散的完整曲线。
- [`coco_train_beta500/val2017_holdout_manifest.json`](calibration/coco_train_beta500/val2017_holdout_manifest.json)：独立留出集 4,340 张 `val2017` 图像清单（排除 160 张早期开发图与 500 张早期 pilot 扫参图）。
- [`coco_val_beta_holdout/results.json`](calibration/coco_val_beta_holdout/results.json) / [`summary.csv`](calibration/coco_val_beta_holdout/summary.csv)：锁参后在 4,340 张留出集上的一次性评测结果。

## 3. 配对 Bootstrap 置信区间 (`bootstrap/`)

基于 1,000 次按图配对重采样（固定同一套支持集，两套对比方法共享每次重采样的图像索引）：

- [main_paired_ci.csv](bootstrap/main_paired_ci.csv)：CD-FSOD 1 / 5 / 10-shot 各域及六域均值「固定 $\beta=0.50$ vs 图扩散」的配对 95% 区间。
- [fusion_beta05_paired_ci.csv](bootstrap/fusion_beta05_paired_ci.csv)：固定 $\beta=0.50$ 下「融合 `A` vs 原生 coarse」在 CD-FSOD 5-shot 与 COCO 4,340 留出集上的配对 95% 区间。
- `raw/`：全部 34 组配对对比的原始 1,000 次重采样 JSON 记录（含 COCO 留出集与 PF-RPN vs UPN）。

## 4. 探索性扫参与逐域回放 (`exploratory/`)

以下目录均为**诊断性 / 早期探索记录**，不参与最终 $\beta$ 锁定规则，单独隔离存档：

- `upn_beta_replay/`：CD-FSOD 六域上的诊断性 $\beta$ 网格回放（用于评估平坦度与有限网格 Oracle 覆盖率：`98.80%` / `98.92%` / `99.32%`）。
- `coco2017_beta100/` 与 `coco2017_pf_beta500/`：早期 COCO pilot 扫参记录（其涉及的图像已从最终 4,340 张 `val2017` 留出集中完全剔除）。
- `upn_coarse_a_encoder_only_*` 与 `upn_native_coarse_*`：各域 5-shot 原始汇总 JSON 与协议记录。
