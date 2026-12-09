import io
import json
import unittest
from contextlib import redirect_stdout

from checkpoint_planner import (
    BudgetConfig,
    CheckpointStore,
    DrillConfig,
    GangCoordinator,
    GangError,
    LeaseAuthority,
    RecoveryPlanner,
    ShardKind,
    ShardSpec,
    TokenBucket,
    BoundedMetadataCache,
    FleetConfig,
    audit_manifest,
    run_double_preemption_drill,
    run_drill_cycles,
    run_fleet_benchmark,
    throughput_ratio,
    transfer_seconds,
)
from checkpoint_planner.cli import main
from checkpoint_planner.drill import commit_checkpoint, make_synthetic_shard
from checkpoint_planner.models import CheckpointManifest, RecoveryTiming, build_shard_specs


class DoublePreemptionDrillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_double_preemption_drill(DrillConfig(seed=76345))
        cls.metrics = cls.report["metrics"]

    def test_default_drill_is_safe_and_passes_slo(self):
        self.assertTrue(self.report["ok"], self.report["safety_violations"])
        self.assertEqual(self.report["safety_violations"], [])
        self.assertLessEqual(self.metrics["recovery_seconds"], 30.0)
        self.assertGreaterEqual(self.metrics["throughput_ratio"], 0.70)
        self.assertTrue(self.metrics["within_recovery_deadline"])
        self.assertTrue(self.metrics["within_throughput_floor"])

    def test_confirmed_steps_are_contiguous_without_duplicates(self):
        self.assertEqual(self.metrics["confirmed_steps"], list(range(1, 13)))
        self.assertEqual(self.metrics["duplicate_confirmed_steps"], 0)
        self.assertEqual(self.metrics["lost_confirmed_steps"], [])

    def test_only_one_current_checkpoint_generation(self):
        self.assertEqual(self.metrics["current_checkpoint_step"], 12)
        self.assertEqual(self.metrics["current_checkpoint_generation"], 2)
        self.assertEqual(len(self.metrics["committed_checkpoint_ids"]), 2)
        self.assertEqual(self.metrics["active_ready_gang_count"], 1)
        self.assertEqual(self.metrics["active_gang_generation"], 3)

    def test_stale_old_commit_is_fenced_and_orphan_data_gc(self):
        self.assertGreaterEqual(self.metrics["stale_commit_rejected"], 1)
        self.assertGreaterEqual(self.metrics["stale_lease_authority_rejections"], 1)
        self.assertGreater(self.metrics["late_async_bytes_landed_non_authoritative"], 0)
        self.assertEqual(self.metrics["gc"]["removed_sessions"], 1)
        self.assertEqual(self.metrics["gc"]["removed_objects"], 8)

    def test_mixed_param_optimizer_generation_is_detected(self):
        codes = self.metrics["mixed_audit_violations"]
        self.assertTrue(any(code.startswith("VERSION_MIX") for code in codes))
        self.assertTrue(any(code.startswith("CHECKPOINT_GENERATION_MIX") for code in codes))
        self.assertTrue(any(code.startswith("SHARD_STEP_MISMATCH") for code in codes))
        self.assertEqual(self.metrics["mixed_checkpoint_recoveries"], 0)

    def test_metadata_and_bandwidth_budgets_are_respected(self):
        cache = self.metrics["metadata_cache"]
        self.assertLessEqual(cache["resident_bytes"], self.metrics["metadata_memory_budget_bytes"])
        self.assertGreater(self.metrics["upload_bandwidth_bps_budget"], 0)
        self.assertLessEqual(
            self.metrics["restore_bytes"],
            self.metrics["upload_estimate_seconds"] * self.metrics["upload_bandwidth_bps_budget"] + 1,
        )

    def test_events_are_chronological_and_json_serializable(self):
        times = [event["t"] for event in self.report["events"]]
        self.assertEqual(times, sorted(times))
        json.dumps(self.report, ensure_ascii=False)

    def test_repeated_cycles_remain_deterministically_safe(self):
        cycles = run_drill_cycles(cycles=3, seed_base=123)
        self.assertTrue(cycles["passed"])
        self.assertEqual(cycles["cycles"], 3)
        self.assertLessEqual(cycles["max_recovery_seconds"], 30.0)
        self.assertGreaterEqual(cycles["min_throughput_ratio"], 0.70)
        self.assertEqual(cycles["total_stale_commits_rejected"], 3)


class FleetBenchmarkTests(unittest.TestCase):
    def test_fleet_isolation_and_resource_budgets(self):
        report = run_fleet_benchmark(
            FleetConfig(
                job_count=12,
                affected_job_count=3,
                cycles=2,
                metadata_memory_bytes=8192,
            )
        )
        self.assertTrue(report["passed"], report.get("invariants"))
        metrics = report["metrics"]
        self.assertLessEqual(metrics["max_recovery_seconds"], 30.0)
        self.assertGreaterEqual(metrics["min_affected_throughput_ratio"], 0.70)
        self.assertGreaterEqual(metrics["min_unaffected_throughput_ratio"], 0.95)
        self.assertLessEqual(
            metrics["metadata_cache_final"]["resident_bytes"],
            report["config"]["metadata_memory_bytes_budget"],
        )
        self.assertLessEqual(
            metrics["max_cycle_upload_bps_estimated"],
            report["config"]["upload_bandwidth_bps"] * 1.0001,
        )
        self.assertEqual(metrics["control_requests_throttled"], 0)
        self.assertGreater(metrics["metadata_cache_final"]["evictions"], 0)
        self.assertEqual(len(report["recovery_records"]), 6)


class LeaseAuthorityTests(unittest.TestCase):
    def test_epoch_fence_rejects_old_node_and_allows_new_generation(self):
        authority = LeaseAuthority()
        lease = authority.acquire_gang("job", ["old-node"], 0.0, 10.0, "run-a")
        self.assertEqual(lease.epoch, 1)
        authority.authorize_node("job", "old-node", 1, 5.0)

        authority.fence_job("job", 6.0, "preemption")
        with self.assertRaises(Exception):
            authority.authorize_node("job", "old-node", 1, 7.0)

        new_lease = authority.acquire_gang("job", ["new-node"], 7.0, 10.0, "run-b")
        self.assertEqual(new_lease.epoch, 3)
        authority.authorize_node("job", "new-node", new_lease.epoch, 8.0)
        with self.assertRaises(Exception):
            authority.authorize_node("job", "old-node", 1, 8.0)

    def test_expired_lease_is_not_authoritative(self):
        authority = LeaseAuthority()
        authority.acquire_gang("job", ["node"], 0.0, 1.0, "run")
        expired = authority.expire_node("job", "node", 1.0)
        self.assertIsNotNone(expired)
        with self.assertRaises(Exception):
            authority.authorize_node("job", "node", 1, 1.0)


class CheckpointStoreTests(unittest.TestCase):
    def _specs(self, count=1, size=128):
        return tuple(
            [ShardSpec("param-r%d" % rank, ShardKind.PARAM, rank, size) for rank in range(count)]
            + [ShardSpec("optimizer-r%d" % rank, ShardKind.OPTIMIZER, rank, size) for rank in range(count)]
        )

    def test_complete_matching_manifest_commits_and_verifies(self):
        store = CheckpointStore()
        specs = self._specs()
        session = store.create_upload(
            upload_id="u1",
            job_id="job",
            target_step=1,
            param_version="p1",
            optimizer_version="o1",
            run_epoch=1,
            gang_generation=1,
            owner_node="n",
            required=specs,
            now=0.0,
        )
        for spec in specs:
            version = "p1" if spec.kind == ShardKind.PARAM else "o1"
            artifact, payload = make_synthetic_shard(
                spec,
                step=1,
                version=version,
                node_id="n",
                run_epoch=1,
                uploaded_at=0.1,
                upload_id="u1",
                seed=1,
            )
            store.put_shard("u1", artifact, payload, 0.1)
        manifest = store.commit_upload("u1", "n", 1, 0.2)
        self.assertEqual(manifest.generation, 1)
        self.assertEqual(store.current["job"], manifest.checkpoint_id)
        self.assertTrue(store.verify_manifest(manifest))
        self.assertEqual(len(session.shards), 2)

    def test_partial_checkpoint_cannot_publish_current(self):
        store = CheckpointStore()
        specs = self._specs(count=2)
        store.create_upload(
            upload_id="partial",
            job_id="job",
            target_step=2,
            param_version="p2",
            optimizer_version="o2",
            run_epoch=1,
            gang_generation=1,
            owner_node="n",
            required=specs,
            now=0.0,
        )
        param_spec = specs[0]
        artifact, payload = make_synthetic_shard(
            param_spec,
            step=2,
            version="p2",
            node_id="n",
            run_epoch=1,
            uploaded_at=0.1,
            upload_id="partial",
            seed=2,
        )
        store.put_shard("partial", artifact, payload, 0.1)
        with self.assertRaises(Exception):
            store.commit_upload("partial", "n", 1, 0.2)
        self.assertNotIn("job", store.current)

    def test_version_mismatch_is_rejected_at_shard_validation(self):
        store = CheckpointStore()
        specs = self._specs()
        store.create_upload(
            upload_id="mix",
            job_id="job",
            target_step=2,
            param_version="p2",
            optimizer_version="o2",
            run_epoch=1,
            gang_generation=1,
            owner_node="n",
            required=specs,
            now=0.0,
        )
        spec = specs[0]
        artifact, payload = make_synthetic_shard(
            spec,
            step=2,
            version="p1-old",
            node_id="n",
            run_epoch=1,
            uploaded_at=0.1,
            upload_id="mix",
            seed=3,
        )
        with self.assertRaises(Exception):
            store.put_shard("mix", artifact, payload, 0.1)

    def test_stale_commit_marks_upload_fenced_and_keeps_current_unchanged(self):
        authority = LeaseAuthority()
        authority.acquire_gang("job", ["n"], 0.0, 10.0, "run")
        store = CheckpointStore()
        specs = self._specs()
        store.create_upload(
            upload_id="old",
            job_id="job",
            target_step=2,
            param_version="p2",
            optimizer_version="o2",
            run_epoch=1,
            gang_generation=1,
            owner_node="n",
            required=specs,
            now=0.0,
        )
        authority.fence_job("job", 5.0, "preempt")
        with self.assertRaises(Exception):
            store.commit_upload("old", "n", 1, 5.1, authority)
        self.assertEqual(store.uploads["old"].status.value, "fenced")
        self.assertEqual(store.stale_commit_count, 1)
        self.assertNotIn("job", store.current)
        gc = store.gc_fenced_uploads(5.2, grace_seconds=0.0, batch_limit=10)
        self.assertEqual(gc["removed_sessions"], 1)

    def test_audit_detects_bad_digest_and_mixed_versions(self):
        bad = CheckpointManifest(
            checkpoint_id="bad",
            job_id="job",
            generation=2,
            step=2,
            param_version="p2",
            optimizer_version="o2",
            world_size=1,
            shards=(
                {
                    "shard_id": "optimizer-r0",
                    "kind": "optimizer",
                    "rank": 0,
                    "step": 1,
                    "version": "o1",
                    "checkpoint_generation": 1,
                    "digest": "x",
                    "object_key": "missing",
                },
            ),
            manifest_digest="wrong",
            committed_at=0.0,
            run_epoch=1,
        )
        codes = audit_manifest(bad, CheckpointStore())
        self.assertIn("MANIFEST_DIGEST_MISMATCH", codes)
        self.assertTrue(any(code.startswith("VERSION_MIX") for code in codes))
        self.assertTrue(any(code.startswith("CHECKPOINT_GENERATION_MIX") for code in codes))
        self.assertIn("MISSING_SHARD_BYTES:optimizer-r0", codes)


class GangTests(unittest.TestCase):
    def test_gang_requires_all_registrations_before_ready(self):
        authority = LeaseAuthority()
        lease = authority.acquire_gang("job", ["a", "b"], 0.0, 10.0, "run")
        coordinator = GangCoordinator(authority)
        gang = coordinator.start("job", lease.epoch, lease.run_id, ["a", "b"], 0.0, generation=1)
        coordinator.register_member(gang, "a", 0.1, authority, lease.epoch)
        with self.assertRaises(Exception):
            coordinator.mark_ready(gang, 0.2)
        coordinator.register_member(gang, "b", 0.2, authority, lease.epoch)
        coordinator.mark_ready(gang, 0.3)
        self.assertEqual(gang.status.value, "ready")
        coordinator.guard_training(gang)
        with self.assertRaises(GangError):
            coordinator.start("job", 2, "other-run", ["a", "b"], 0.4)

    def test_aborted_gang_cannot_register_and_only_one_active(self):
        coordinator = GangCoordinator()
        gang = coordinator.start("job", 1, "run-a", ["a"], 0.0)
        coordinator.abort(gang, 1.0, "preempt")
        with self.assertRaises(Exception):
            coordinator.register_member(gang, "a", 1.1)
        gang_b = coordinator.start("job", 2, "run-b", ["a"], 1.2)
        self.assertEqual(coordinator.active_gang("job").gang_id, gang_b.gang_id)


class BudgetTests(unittest.TestCase):
    def test_metadata_cache_is_bounded_and_lru_evicts(self):
        cache = BoundedMetadataCache(100)
        cache.put("a", {"v": 1}, 60)
        cache.put("b", {"v": 2}, 60)
        self.assertLessEqual(cache.resident_bytes, 100)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), {"v": 2})
        self.assertGreaterEqual(cache.evictions, 1)

    def test_token_bucket_and_throughput_model(self):
        bucket = TokenBucket(10, capacity=10, now=0.0)
        self.assertTrue(all(bucket.consume(0.0) for _ in range(10)))
        self.assertFalse(bucket.consume(0.0))
        self.assertTrue(bucket.consume(1.0))
        self.assertAlmostEqual(throughput_ratio(0.1, (1.0,), 10), 1.0)
        self.assertLess(throughput_ratio(0.1, (10.0,), 10), 0.70)
        self.assertGreater(transfer_seconds(1024, 1024, shard_count=1), 0.0)


class RecoveryPlannerTests(unittest.TestCase):
    def _small_store_and_planner(self, budget=None):
        config = DrillConfig(
            job_id="unit-job",
            world_size=2,
            shard_size_bytes=1024,
            initial_step=1,
            checkpoint_step=2,
            budget=budget or BudgetConfig(
                restore_bandwidth_bps=1024 * 1024,
                metadata_memory_bytes=1024 * 1024,
            ),
        )
        authority = LeaseAuthority()
        lease = authority.acquire_gang(config.job_id, ["node"], 0.0, 10.0, "run")
        store = CheckpointStore()
        specs = build_shard_specs(config.world_size, config.shard_size_bytes)
        manifest = commit_checkpoint(
            store,
            config,
            specs,
            upload_id="seed",
            step=config.initial_step,
            param_version="p1",
            optimizer_version="o1",
            run_epoch=lease.epoch,
            node_id="node",
            now=0.0,
            authority=authority,
        )
        return config, store, RecoveryPlanner(store, config.budget), manifest

    def test_plan_resumes_after_complete_checkpoint(self):
        config, store, planner, manifest = self._small_store_and_planner()
        plan = planner.plan(
            config.job_id,
            1.0,
            timing=RecoveryTiming(
                detection_fence_s=0,
                scheduling_s=0,
                gang_setup_s=0,
                manifest_selection_s=0,
                integrity_verify_s=0,
                startup_s=0,
            ),
        )
        self.assertEqual(plan.checkpoint_id, manifest.checkpoint_id)
        self.assertEqual(plan.resume_step, 2)
        self.assertLessEqual(plan.recovery_seconds, 30.0)
        self.assertTrue(plan.meets_recovery_deadline)

    def test_tight_bandwidth_makes_deadline_infeasible(self):
        tight = BudgetConfig(restore_bandwidth_bps=1, metadata_memory_bytes=1024 * 1024)
        config, store, planner, manifest = self._small_store_and_planner(tight)
        plan = planner.plan(config.job_id, 1.0, timing=RecoveryTiming())
        self.assertFalse(plan.meets_recovery_deadline)
        self.assertGreater(plan.recovery_seconds, 30.0)

class CliTests(unittest.TestCase):
    def test_cli_json_drill(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["--json", "--seed", "1", "--world-size", "4", "--shard-mib", "1"])
        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["ok"])

    def test_cli_strict_fleet(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["--fleet", "--fleet-jobs", "8", "--affected-jobs", "2", "--fleet-cycles", "1", "--strict"])
        self.assertEqual(code, 0)
        self.assertIn("PASS", output.getvalue())


if __name__ == "__main__":
    unittest.main()
