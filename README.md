# accelerator-preemption-checkpoint-planner

加速器训练作业在**连续抢占、租约过期、旧节点异步上传收尾、新 Gang 建立期间再次被抢占**
场景下的检查点恢复规划器与确定性故障演练器。

本项目只使用 Python 标准库，兼容 Python 3.8+，不连接真实 GPU、NCCL、对象存储或调度器。
它把必须保证的租约栅栏、Gang 原子性、检查点代次、参数/优化器完整性、步骤连续性、
SLO 和资源预算抽成可执行模型，并用 24 个 `unittest` 用例反复验证。

## 故障模型

内置演练严格复现题面链路：

1. 初始作业已有一个完整恢复点 `step=10`，包含每个 rank 的参数分片和优化器分片。
2. `step=12` 的新检查点开始写入；只有部分新参数分片进入独立 staging 会话，
   优化器仍绑定 `step=10`。
3. 第一次抢占发生；旧 Gang 中止，但旧节点租约稍后才过期。
4. 租约过期后，旧节点一批在途异步上传才在数据面落地；旧节点随后尝试提交检查点。
5. 调度器建立第二个 Gang，但成员尚未完成 barrier 时遭遇第二次抢占，整个新 Gang 代次中止。
6. 最终实例只选择最后一个**完整且校验通过**的 `step=10` 检查点，重建唯一 Gang，
   恢复全部参数与优化器分片，从 `step=11` 继续。
7. 恢复后训练推进到 `step=12`，提交新的完整检查点并保留父代谱系；旧 staging 孤儿数据
   经有界 GC 回收。

错误实现会把“新参数分片 + 旧优化器分片”拼成一个声称 `step=12` 的混合代次，导致
已确认步骤重复、梯度版本错位或静默参数污染。本项目的审计器会明确报告
`VERSION_MIX`、`SHARD_STEP_MISMATCH`、`CHECKPOINT_GENERATION_MIX`、摘要错误和缺片。

## 核心不变量

- **一个作业只有一个有效执行实例**：`LeaseAuthority` 为每次调度 incarnation 分配单调
  `epoch`；租约过期、控制器 fence 或新 Gang 获取都会推进栅栏水位。旧 epoch 的分片提交、
  检查点 commit 和 Gang 注册一律拒绝。
- **一个作业只有一个当前检查点代次**：检查点上传使用唯一 `upload_id` 和独立
  `staging/<upload_id>/` 命名空间；只有所有必需的 param/optimizer 分片到齐、版本一致、
  摘要匹配后，才生成不可变 manifest，并原子切换 `current` 指针。
- **参数与优化器必须属于同一恢复点**：每个分片携带 `step`、`kind`、`version`、
  `run_epoch`、`checkpoint_generation`、`digest` 和逻辑大小；commit 时逐片校验。
- **已确认步骤不丢不重**：当前完整 manifest 的 `step` 是最高可恢复确认点，恢复后从
  `step + 1` 开始；内置演练最终确认步骤为连续的 `1..12`，重复数为 0、丢失为空。
- **旧节点不能提交结果**：租约过期后落地的异步字节只可能成为孤立 staging 数据；
  旧 epoch 的 `commit_upload` 被 fence，不会发布当前指针。
- **Gang 建立是原子的**：所有预期节点必须携带同一 fence epoch 注册并完成 barrier，
  Gang 才进入 `READY`；建立期间被抢占则整个 generation 作废，部分注册不能进入训练。
- **恢复 SLO 可计算**：恢复时间由故障检测/fence、调度、Gang 建立、manifest 选择、
  带宽受限恢复、校验和启动阶段组成。默认模型为 `7.64s`，低于 `30s` 上限。
- **吞吐底线可验证**：默认恢复后 10 步 warmup 窗口的吞吐比约 `0.830`，高于 `0.70`。
- **固定预算有记账**：上传/恢复带宽、并发传输数、控制面 rps 和元数据内存均有配置；
  元数据热缓存使用硬字节上限的 LRU，权威 manifest 仍保存在存储中，冷条目可淘汰后重载。
- **未受影响作业隔离**：舰队演练使用独立恢复并发池、控制面令牌桶和带宽估算；
  未受影响作业不进入恢复队列。默认 24 作业、6 个受影响、8 轮压力下，含排队的最大恢复
  时间约 `15.37s`，未受影响作业吞吐比约 `0.99985`。
- **不允许靠丢弃旧检查点从头训练**：安全路径从完整父代恢复并提交新代次；GC 只回收
  已 fence/abort 的 staging 会话，已提交 manifest 引用的对象不会删除。

## 目录

```text
checkpoint_planner/
  models.py           # 配置、枚举、检查点/Gang/恢复计划数据模型
  budget.py           # 令牌桶、带宽时间估算、有界 LRU 元数据缓存、吞吐模型
  fencing.py          # 作业级租约与单调 fence epoch 权威
  checkpoint_store.py # 隔离上传会话、不可变分片、原子 manifest 发布、校验、GC
  gang.py             # Gang FORMING -> READY/ABORTED 原子状态机
  recovery.py         # 恢复计划、SLO 计算、混合代次审计
  drill.py            # 双次抢占端到端确定性演练与多轮聚合
  fleet.py            # 多作业恢复排队、预算和未受影响作业隔离演练
  cli.py              # 命令行/JSON/严格模式入口
  __main__.py         # python -m checkpoint_planner
tests/
  test_checkpoint_planner.py # 24 个 unittest 用例
run_checks.sh         # 编译、测试、单作业演练、多轮和舰队检查
```

## 运行测试与演练

```bash
python3 -m unittest discover -s tests -v
./run_checks.sh

# 默认双次抢占演练，人类可读报告；--strict 在不变量/SLO 失败时返回非零
python3 -m checkpoint_planner --strict

# 机器可读报告
python3 -m checkpoint_planner --json > /tmp/checkpoint-report.json

# 多种子/多轮重复演练
python3 -m checkpoint_planner --cycles 16 --seed 20261209 --strict

# 多作业抢占、恢复排队和固定预算隔离演练
python3 -m checkpoint_planner --fleet --strict
python3 -m checkpoint_planner --fleet --json
```

调整单作业规模：

```bash
python3 -m checkpoint_planner --world-size 16 --shard-mib 128 --json
```

## Python API

```python
from checkpoint_planner import DrillConfig, run_double_preemption_drill

report = run_double_preemption_drill(DrillConfig(seed=20261209))
assert report["ok"]
assert report["metrics"]["recovery_seconds"] <= 30.0
assert report["metrics"]["throughput_ratio"] >= 0.70
assert report["metrics"]["duplicate_confirmed_steps"] == 0
assert report["metrics"]["lost_confirmed_steps"] == []
```

也可以直接组合协议组件：

```python
from checkpoint_planner import (
    BudgetConfig, CheckpointStore, DrillConfig, GangCoordinator,
    LeaseAuthority, RecoveryPlanner, build_shard_specs,
)

config = DrillConfig(world_size=8, shard_size_bytes=64 * 1024 * 1024)
budget = BudgetConfig()
authority = LeaseAuthority()
store = CheckpointStore()
gangs = GangCoordinator(authority)
planner = RecoveryPlanner(store, budget)

lease = authority.acquire_gang(config.job_id, config.final_nodes, 0.0, 30.0, "run-c")
gang = gangs.start(config.job_id, lease.epoch, lease.run_id, config.final_nodes, 0.0)
# 注册成员、提交完整检查点、fence 旧 epoch 后，调用 planner.plan(...)
```

## 验收映射

| 题面要求 | 实现机制 | 回归覆盖 |
| --- | --- | --- |
| 唯一有效执行实例 | 单调 lease/fence epoch + 唯一 active Gang | `test_epoch_fence_rejects_old_node_and_allows_new_generation`、`test_only_one_current_checkpoint_generation` |
| 唯一检查点代次 | 唯一 `current` 指针 + 不可变 manifest + 独立上传命名空间 | `test_complete_matching_manifest_commits_and_verifies`、`test_only_one_current_checkpoint_generation` |
| 已确认步不丢不重 | 完整 manifest step 作为恢复高水位，连续步骤断言 | `test_confirmed_steps_are_contiguous_without_duplicates` |
| 参数与优化器完整恢复点 | 全量 ShardSpec、版本/摘要/代次校验，缺片禁止提交 | `test_partial_checkpoint_cannot_publish_current`、`test_version_mismatch_is_rejected_at_shard_validation` |
| 旧节点失效后不能提交 | 租约过期/epoch fence，commit 拒绝并标记 FENCED | `test_stale_commit_marks_upload_fenced_and_keeps_current_unchanged`、默认演练 `test_stale_old_commit_is_fenced_and_orphan_data_gc` |
| 混合新旧分片可识别 | `audit_manifest` 输出版本、步骤、代次、摘要、缺片违规码 | `test_audit_detects_bad_digest_and_mixed_versions`、默认演练混合审计测试 |
| 恢复 ≤ 30 秒 | 分阶段确定性计时与带宽估算 | 默认演练、`test_tight_bandwidth_makes_deadline_infeasible`、多轮/舰队测试 |
| 吞吐 ≥ 故障前 70% | warmup 倍率窗口吞吐模型 | 默认演练断言约 `0.830` |
| 上传带宽/元数据固定预算 | 带宽时间估算、令牌桶、硬上限 LRU | `test_metadata_cache_is_bounded_and_lru_evicts`、舰队预算测试 |
| 未受影响作业不降级 | 独立恢复池、公平并发、控制面限流、未受影响吞吐模型 | `test_fleet_isolation_and_resource_budgets` |
| 不丢弃旧检查点从头训练 | 从完整父代恢复并提交新代次，GC 只清孤立 staging | 默认演练谱系断言、`test_stale_commit...gc` |

## 真实系统落地映射

本仓库是协议和容量模型，不是真实训练运行时。接入真实加速器训练时，应把这些模型
替换为生产组件：

- 用 Kubernetes/etcd/协调服务保存 lease、`run_epoch`、`gang_generation` 和检查点
  `current` 指针，并使用 CAS/事务提交。
- 对象存储上传使用带 fence epoch 的条件写或独立 upload session；manifest 提交使用
  原子条件切换，避免旧节点在租约失效后发布。
- FSDP/DCP 或自定义分片检查点需要把 `(step, param_version, optimizer_version,
  layout/generation, rank, shard digest)` 写入 manifest，并在加载后逐片校验。
- Gang 应在所有 rank 注册并完成 barrier 后才允许首个训练 step；第二次抢占时整代
  中止，不能复用部分建立的通信器或布局缓存。
- 用真实时钟替换阶段耗时，用 `torch.cuda.max_memory_allocated()`、存储客户端指标和
  网络带宽指标替换本仓库的确定性容量数字。
- 将 `--strict` 演练和多种子混沌场景接入 CI/预发混沌工程，持续验证 30 秒恢复、70%
  吞吐、预算和隔离不变量。

## 验证结果

- `python3 -m unittest discover -s tests -v`：`Ran 24 tests ... OK`（Python 3.14.4）。
- CPython 3.8.2 下编译和同一套测试同样全部通过。
- `./run_checks.sh` 会执行编译、24 个测试、默认严格演练、4 轮重复演练和舰队预算演练。
