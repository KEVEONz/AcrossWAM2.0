# Qwen Flow36 seed-1正式评测的提前并行门（2026-10-22 14:08）

原[seed-1评测控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_qwen_flow36_seed1_paired_full50n50_after_training_20261022.py)要求seed-1两臂75k训练与seed-0正式**双臂**50×50全部`COMPLETE`，才准入GPU1/2/3/5。实际上seed-1回合只需seed-0 direct臂完整postflight后冻结的每任务50粒accepted seed；seed-0 no-world臂在GPU0/4/6/7运行，与seed-1评测卡不重叠。现在控制器在seed-1两臂均完成final/best导出、seed-0 direct 2500回合审计`PASS`、配对种子清单自哈希和源审计SHA一致后即可启动两臂seed-1重放烟测与50×50评测。若seed-0 no-world尚未完毕，seed-1评测可以并行；最终跨训练seed统计仍等待seed-0双臂严格同seed postflight `PASS`，失败则关闭而不产生成绩。

提前门保持原50任务×50回合、两臂seed-1已完成75k、best权重SHA、评测入口、`demo_randomized`、RT 32spp、单槽/GPU、replan12及每任务同一ordered accepted seed不变。核验时逐项对照seed-0 direct原始`summary.json`的episode顺序和SHA；不能使用经JSON键排序后的审计映射键顺序。新执行清单schema为`qwen-flow36-seed1-paired-full50n50/2`，只冻结此时已经存在的seed-0 direct审计与种子清单；seed-0 no-world与双臂配对审计的SHA在seed-1最终配对报告中追加，不提前假设其结果。统计聚合器仍要求对应队列`COMPLETE`和原始summary/meta复验。

变更前先核实seed-1评测PID`3379587`和统计PID`3400267`均在等待且无子进程；仅停止这两个无GPU控制器，未停止seed-1训练、seed-0正式评测或VAM2 Flow36训练。发现JSON审计键排序与回合顺序不同后，又在提前门触发前停止并修正了两个空等控制器。最终控制器源码SHA-256为`9c6a09efd7c7afc345dd351b3000e8c205d188c361e8e859bfdeb62422332c67`。[定向门禁测试](/data/vam2_backbone_swap_20261018/tests/acrosswam2/test_qwen_seed1_early_eval_gate.py)3 passed，覆盖direct审计与种子清单缺失、原始summary/种子篡改、上游停止和最终seed-0配对失败拒绝；语法和`--verify-only`通过。seed-1评测控制PID`3417839`与统计控制PID`3417962`已在主机进程表核实存活，均`WAIT_DEPENDENCIES`、不占GPU，训练和原评测进程亦存活。

14:08 seed-1 no-world训练约5.5k/75k，seed-0 direct正式评测为11/50任务，故新并行门尚未触发，也没有seed-1闭环结果。预计节约的只是seed-0 no-world与seed-1评测**可重叠的实际时段**；若seed-1训练完得更晚或资源门不过，则不会凭此修补声称节约了确定小时数。
