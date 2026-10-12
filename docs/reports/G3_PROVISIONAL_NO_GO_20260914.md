# G3 Provisional Decision — NO-GO for the 2k Residual Claim

> 日期：2026-09-14  
> 范围：AcrossWAM2 E1/E2D/E2R/E2W seed-0、2,000-step机制筛查  
> 判定：**Provisional NO-GO**；不进入2k合同的残差多seed主张

## 1. Closed-loop evidence

统一协议为 `libero_spatial` 全10任务、每任务10 episodes、seed 0、execution chunk 8。100个 episode key 在四臂间完全配对。

| Arm | Success | Rate | Delta vs E1 | Exact McNemar p |
|---|---:|---:|---:|---:|
| E1 no-world | 1/100 | 1% | — | — |
| E2D direct | 2/100 | 2% | +1 pp | 1.0 |
| E2R residual | 1/100 | 1% | 0 pp | 1.0 |
| E2W wider action | 1/100 | 1% | 0 pp | 1.0 |

所有方法均接近地板；E2R既未超过E1和E2W，也未超过E2D。该结果不能支持“残差预测提升机器人成功率”。

## 2. Causal world-use evidence

在128个固定validation样本上，E2D/E2R的world gate分别为 `0.017801/0.017785`，几乎等于 sigmoid(-4) 初始化。将gate强制为0时，相对默认动作预测的MSE仅为 `2.26e-6/2.85e-6`；future token置零或跨batch打乱后的预测变化进一步低至 `1e-7` 量级。由此可见，2k模型的动作路径几乎没有因果使用世界条件。

`future_time_swap` 只是重排展平token；当前fusion未注入显式时间位置，因此cross-attention对该操作具有置换不变性。其近零差异用于暴露结构缺口，不能解释为模型学会时序不变性。

## 3. Attribution boundary

2k训练是工程与机制screen：per-device batch 2、4卡effective batch 8、adapter-only Qwen3.5。历史紧凑WAM1参考训练为25k optimizer steps、effective batch 128、full-backbone SFT。两者的数据暴露与可训练容量不等价，因此当前1--2%成功率首先说明AcrossWAM2 action core尚未成熟，不能据此否定或肯定world/residual结构本身。

## 4. Decision and next gate

1. 冻结并保留2k负结果，不追加同合同seeds 1/2浪费算力。
2. 先执行 `E1-MATURE-S0`：no-world、full Qwen3.5 SFT、effective batch 128、25k steps、held-out validation选best；这与历史紧凑WAM1对齐主要训练规模，但仍需披露架构、数据split与action-head差异。
3. 若成熟E1仍在闭环地板，转向action归一化、7/32维映射、chunk执行、L1/flow head和数据采样审计；不得加入VAM2掩盖控制失败。
4. 若成熟E1显著学会控制，再按完全相同的成熟合同重训E2D/E2R/E2W，并重新执行world-use因果门禁与paired closed-loop。

## 5. Evidence paths

- Paired screen: `results/eval_runs/libero/acrosswam2_e2_paired_screen/20260913_paired_screen_spatial_t10e10_chunk8/`
- E2D causal audit: `results/acrosswam2/formal_e2/world_causal_e2d_s0.json`
- E2R causal audit: `results/acrosswam2/formal_e2/world_causal_e2r_s0.json`
- Mature E1 config: `starVLA/config/training/acrosswam2_libero_e1_l1_mature_formal_s0.yaml`
- Resume-safe launcher: `experiments/run_scripts/run_e1_mature_formal.sh`
