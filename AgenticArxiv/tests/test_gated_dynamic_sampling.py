import sys
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from rl.dynamic_sampling import (
    DynamicSample,
    DynamicSamplingBuffer,
    make_dynamic_sampling_rollout_func,
)


def _sample(task_id: str, reward: float) -> DynamicSample:
    return DynamicSample(
        prompt_ids=[1, 2],
        completion_ids=[3, 4],
        env_mask=[1, 1],
        task_id=task_id,
        trajectory={"task_id": task_id},
        reward=reward,
    )


class _DummyTrainer:
    num_generations = 4
    state = None


class TestGatedDynamicSampling(unittest.TestCase):
    def test_positive_anchor_rejects_all_negative_group(self):
        buf = DynamicSamplingBuffer(
            target_groups=1,
            group_size=4,
            reward_std_threshold=0.0,
            min_max_reward=0.8,
        )
        # All-negative high-std group like analyze_* [-0.25, -0.25, -0.25, -0.75]
        neg_group = [_sample("analyze_a", r) for r in (-0.25, -0.25, -0.25, -0.75)]
        self.assertFalse(buf.add_group(neg_group))
        self.assertEqual(buf.rejected_low_max_reward, 1)

        # Positive-anchored group passes
        pos_group = [_sample("chain_a", r) for r in (1.0, 1.0, -0.25, 1.0)]
        self.assertTrue(buf.add_group(pos_group))
        self.assertTrue(buf.complete)

    def test_family_cap_enforces_diversity_across_parametric_prefixes(self):
        buf = DynamicSamplingBuffer(
            target_groups=2,
            group_size=4,
            reward_std_threshold=0.0,
            max_groups_per_family=1,
        )
        g1 = [_sample("infeasible_zero_index", r) for r in (1.0, 0.0, 1.0, 1.0)]
        g2 = [_sample("augp1_infeasible_zero_index_six", r) for r in (1.0, 0.0, 1.0, 1.0)]
        g3 = [_sample("augp1_read_ai5_default_cv_ref2", r) for r in (1.0, 0.0, 1.0, 1.0)]

        self.assertTrue(buf.add_group(g1))
        self.assertIn("infeasible", buf.saturated_families)
        self.assertFalse(buf.add_group(g2))
        self.assertEqual(buf.rejected_family_cap, 1)
        self.assertTrue(buf.add_group(g3))
        self.assertTrue(buf.complete)

    def test_rollout_wrapper_filters_all_neg_and_caps_infeasible(self):
        reward_map = {
            "analyze_fail": [-0.25, -0.25, -0.25, -0.75],
            "infeasible_a": [1.0, 0.0, 1.0, 1.0],
            "augp1_infeasible_b": [1.0, 0.0, 1.0, 1.0],
            "augp1_infeasible_c": [1.0, 0.0, 1.0, 1.0],
            "read_ok": [1.0, 0.2, 1.0, 1.0],
            "chain_ok": [1.0, 0.3, 1.0, 1.0],
        }
        rows = [
            {"task_id": tid, "prompt": [{"role": "user", "content": tid, "_task_id": tid}]}
            for tid in reward_map
        ]

        def fake_rollout(prompts, trainer):
            n = len(prompts)
            return {
                "prompt_ids": [[1, 2] for _ in range(n)],
                "completion_ids": [[3, 4] for _ in range(n)],
                "logprobs": None,
                "env_mask": [[1, 1] for _ in range(n)],
                "trajectory_results": [{"i": i} for i in range(n)],
            }

        def fake_reward(completions, task_id, trainer_state, trajectory_results):
            out = []
            for start in range(0, len(task_id), 4):
                out.extend(reward_map[task_id[start]])
            return out

        wrapper = make_dynamic_sampling_rollout_func(
            fake_rollout,
            prompt_rows=rows,
            preview_reward_func=fake_reward,
            reward_std_threshold=0.0,
            max_resample_attempts=16,
            seed=42,
            min_max_reward=0.8,
            max_groups_per_family=1,
        )

        # Initial batch tries analyze_fail + two infeasible tasks (3 groups -> 12 samples)
        init_tids = ["analyze_fail", "infeasible_a", "augp1_infeasible_b"]
        init_prompts = [
            [{"role": "user", "content": tid, "_task_id": tid}]
            for tid in init_tids
            for _ in range(4)
        ]
        res = wrapper(init_prompts, _DummyTrainer())
        accepted_groups = [res["task_id"][i] for i in range(0, len(res["task_id"]), 4)]
        self.assertEqual(len(accepted_groups), 3)
        self.assertNotIn("analyze_fail", accepted_groups)
        self.assertEqual(
            sum(1 for t in accepted_groups if "infeasible" in t),
            1,
        )
        self.assertIn("read_ok", accepted_groups)
        self.assertIn("chain_ok", accepted_groups)


    def test_fallback_neutral_pads_only_zero_variance_groups(self):
        reward_map = {
            "analyze_fail": [-0.25, -0.25, -0.25, -0.75],
            "infeasible_a": [1.0, 0.0, 1.0, 1.0],
            "augp1_infeasible_b": [1.0, 0.0, 1.0, 1.0],
            "read_sat": [1.0, 1.0, 1.0, 1.0],
            "chain_sat": [1.0, 1.0, 1.0, 1.0],
        }
        rows = [
            {"task_id": tid, "prompt": [{"role": "user", "content": tid, "_task_id": tid}]}
            for tid in reward_map
        ]

        def fake_rollout(prompts, trainer):
            n = len(prompts)
            return {
                "prompt_ids": [[1, 2] for _ in range(n)],
                "completion_ids": [[3, 4] for _ in range(n)],
                "logprobs": None,
                "env_mask": [[1, 1] for _ in range(n)],
                "trajectory_results": [{"i": i} for i in range(n)],
            }

        def fake_reward(completions, task_id, trainer_state, trajectory_results):
            out = []
            for start in range(0, len(task_id), 4):
                out.extend(reward_map[task_id[start]])
            return out

        wrapper = make_dynamic_sampling_rollout_func(
            fake_rollout,
            prompt_rows=rows,
            preview_reward_func=fake_reward,
            reward_std_threshold=0.0,
            max_resample_attempts=4,
            seed=42,
            min_max_reward=0.8,
            max_groups_per_family=1,
            fallback_neutral=True,
        )
        init_tids = ["analyze_fail", "infeasible_a", "read_sat"]
        init_prompts = [
            [{"role": "user", "content": tid, "_task_id": tid}]
            for tid in init_tids
            for _ in range(4)
        ]
        res = wrapper(init_prompts, _DummyTrainer())
        accepted = [res["task_id"][i] for i in range(0, len(res["task_id"]), 4)]
        self.assertEqual(len(accepted), 3)
        self.assertIn("infeasible_a", accepted)
        self.assertNotIn("analyze_fail", accepted)
        self.assertNotIn("augp1_infeasible_b", accepted)
        self.assertEqual(res["dynamic_sampling_stats"]["fallback_neutral_groups"], 2)

if __name__ == "__main__":
    unittest.main()
