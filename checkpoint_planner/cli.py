"""Command-line entry point for the checkpoint recovery planner."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional, Sequence

from .drill import run_double_preemption_drill, run_drill_cycles
from .fleet import FleetConfig, run_fleet_benchmark
from .models import DrillConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m checkpoint_planner",
        description="Deterministic accelerator preemption checkpoint recovery planner.",
    )
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--strict", action="store_true", help="return non-zero when an SLO/invariant fails")
    parser.add_argument("--cycles", type=int, default=1, help="repeat the double-preemption drill N times")
    parser.add_argument("--seed", type=int, default=20261209, help="deterministic seed for the drill")
    parser.add_argument("--world-size", type=int, default=8, help="number of ranks/shard groups")
    parser.add_argument("--shard-mib", type=int, default=64, help="logical size of each state shard in MiB")
    parser.add_argument("--fleet", action="store_true", help="run the multi-job isolation and budget benchmark")
    parser.add_argument("--fleet-jobs", type=int, default=24, help="fleet benchmark job count")
    parser.add_argument("--affected-jobs", type=int, default=6, help="affected jobs in fleet benchmark")
    parser.add_argument("--fleet-cycles", type=int, default=8, help="fleet benchmark cycles")
    return parser


def _print_json(payload: Dict[str, Any]) -> None:
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2, sort_keys=False)
    sys.stdout.write("\n")


def _format_drill(report: Dict[str, Any]) -> str:
    metrics = report["metrics"]
    plan = report["recovery_plan"]
    lines: List[str] = []
    lines.append("== 加速器抢占检查点恢复演练 ==")
    lines.append("结果: %s" % ("PASS" if report["ok"] else "FAIL"))
    lines.append(
        "恢复时间: %.2fs / 上限 %.0fs (%s)"
        % (
            metrics["recovery_seconds"],
            metrics["recovery_deadline_s"],
            "满足" if metrics["within_recovery_deadline"] else "超限",
        )
    )
    lines.append(
        "恢复后吞吐比: %.3f / 下限 %.2f (%s)"
        % (
            metrics["throughput_ratio"],
            metrics["throughput_floor"],
            "满足" if metrics["within_throughput_floor"] else "不满足",
        )
    )
    lines.append(
        "权威检查点: %s step=%s generation=%s"
        % (
            metrics["current_checkpoint_id"],
            metrics["current_checkpoint_step"],
            metrics["current_checkpoint_generation"],
        )
    )
    lines.append(
        "确认步骤: 1..%d，重复=%d，丢失=%s"
        % (
            metrics["confirmed_step_count"],
            metrics["duplicate_confirmed_steps"],
            metrics["lost_confirmed_steps"] or "无",
        )
    )
    lines.append(
        "旧 epoch 提交被拒: %d；租约权威拒绝: %d；旧批次仅落地字节: %d"
        % (
            metrics["stale_commit_rejected"],
            metrics["stale_lease_authority_rejections"],
            metrics["late_async_bytes_landed_non_authoritative"],
        )
    )
    cache = metrics["metadata_cache"]
    lines.append(
        "元数据热缓存: %d/%d bytes，LRU 淘汰=%d"
        % (cache["resident_bytes"], metrics["metadata_memory_budget_bytes"], cache["evictions"])
    )
    lines.append(
        "上传带宽预算: %d B/s；新检查点估算上传 %.2fs；GC 删除会话=%s 对象=%s bytes=%s"
        % (
            metrics["upload_bandwidth_bps_budget"],
            metrics["upload_estimate_seconds"],
            metrics["gc"]["removed_sessions"],
            metrics["gc"]["removed_objects"],
            metrics["gc"]["removed_bytes"],
        )
    )
    lines.append("")
    lines.append("-- 关键时间线 --")
    for event in report["events"]:
        lines.append(
            "t=%6.2fs %-38s %s"
            % (event["t"], event["type"], event["message"])
        )
    mixed = metrics["mixed_audit_violations"]
    lines.append("")
    lines.append("混合分片审计违规码: %s" % (", ".join(mixed) if mixed else "无"))
    if report["safety_violations"]:
        lines.append("安全违规:")
        for violation in report["safety_violations"]:
            lines.append("  - %s" % violation)
    else:
        lines.append("安全不变量: 全部满足（唯一执行实例、唯一当前代次、无丢步/重步、旧提交被 fence）")
    return "\n".join(lines)


def _format_cycles(report: Dict[str, Any]) -> str:
    lines = [
        "== 连续抢占多轮演练 ==",
        "结果: %s" % ("PASS" if report["passed"] else "FAIL"),
        "轮数: %d，种子基值: %s" % (report["cycles"], report["seed_base"]),
        "最大恢复时间: %.2fs / 30s" % report["max_recovery_seconds"],
        "最小吞吐比: %.3f / 0.70" % report["min_throughput_ratio"],
        "累计旧提交拒绝: %d" % report["total_stale_commits_rejected"],
        "",
    ]
    for cycle in report["cycle_reports"]:
        lines.append(
            "cycle %02d seed=%s ok=%s recovery=%.2fs throughput=%.3f stale=%d"
            % (
                cycle["cycle"],
                cycle["seed"],
                cycle["ok"],
                cycle["recovery_seconds"],
                cycle["throughput_ratio"],
                cycle["stale_commit_rejected"],
            )
        )
    return "\n".join(lines)


def _format_fleet(report: Dict[str, Any]) -> str:
    metrics = report["metrics"]
    config = report["config"]
    cache = metrics["metadata_cache_final"]
    lines = [
        "== 多作业抢占/恢复隔离与预算演练 ==",
        "结果: %s" % ("PASS" if report["passed"] else "FAIL"),
        "作业: total=%d affected=%d unaffected=%d cycles=%d"
        % (config["job_count"], config["affected_job_count"], config["unaffected_job_count"], config["cycles"]),
        "最大恢复时间(含排队): %.2fs / %.0fs" % (metrics["max_recovery_seconds"], config["recovery_deadline_s"]),
        "最大排队等待: %.2fs" % metrics["max_queue_wait_seconds"],
        "受影响作业最小吞吐比: %.3f / %.2f" % (metrics["min_affected_throughput_ratio"], config["affected_throughput_floor"]),
        "未受影响作业最小吞吐比: %.3f / %.2f" % (metrics["min_unaffected_throughput_ratio"], config["unaffected_throughput_floor"]),
        "控制请求: %d，限流拒绝: %d，预算 %d rps"
        % (metrics["total_control_requests"], metrics["control_requests_throttled"], config["max_control_rps"]),
        "元数据峰值/最终: %d/%d bytes，LRU 淘汰=%d"
        % (metrics["metadata_resident_peak_bytes"], cache["resident_bytes"], cache["evictions"]),
        "上传带宽峰值估算: %.0f / %d B/s"
        % (metrics["max_cycle_upload_bps_estimated"], config["upload_bandwidth_bps"]),
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.fleet:
        fleet_config = FleetConfig(
            job_count=args.fleet_jobs,
            affected_job_count=args.affected_jobs,
            cycles=args.fleet_cycles,
        )
        result = run_fleet_benchmark(fleet_config)
        if args.json:
            _print_json(result)
        else:
            print(_format_fleet(result))
        return 0 if result["passed"] or not args.strict else 1

    if args.cycles > 1:
        result = run_drill_cycles(cycles=args.cycles, seed_base=args.seed)
        if args.json:
            _print_json(result)
        else:
            print(_format_cycles(result))
        return 0 if result["passed"] or not args.strict else 1

    config = DrillConfig(
        seed=args.seed,
        world_size=args.world_size,
        shard_size_bytes=args.shard_mib * 1024 * 1024,
        partial_param_batch_count=min(5, args.world_size),
    )
    report = run_double_preemption_drill(config)
    if args.json:
        _print_json(report)
    else:
        print(_format_drill(report))
    return 0 if report["ok"] or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
