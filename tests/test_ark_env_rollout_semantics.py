import sys
import unittest
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from agent_ark.ark_env.ark_env import ArkEnv  # noqa: E402
from agent_ark.ark_env.ark_sub_env import ArkSubEnv  # noqa: E402
from agent_ark.ark_eval.run_api_agent import summarize_attempt_rewards  # noqa: E402
from agent_ark.ark_eval.run_api_agent import collect_step_messages  # noqa: E402
from agent_ark.ark_eval.trajectory_io import build_eval_trajectory_record  # noqa: E402


class FakeSubEnv:
    def __init__(self, step_results, *, max_attempts=2, max_steps_per_attempt=1):
        self.ml_unity_id_map = {1: 1}
        self.step_results = list(step_results)
        self.step_calls = 0
        self.reset_calls = []
        self.env_info_mgr = SimpleNamespace(
            env_config={
                'task_name': 'task-a',
                'group_seed': 123,
                'env_id': 0,
                'max_attempts': max_attempts,
                'max_steps_per_attempt': max_steps_per_attempt,
            }
        )

    def step(self, actions, info=None):
        del actions, info
        result = self.step_results[self.step_calls]
        self.step_calls += 1
        return deepcopy(result)

    def reset(self, task_name=None, group_seed=None, env_id=None, coordination=None):
        del coordination
        self.reset_calls.append({'task_name': task_name, 'group_seed': group_seed, 'env_id': env_id})
        self.env_info_mgr.env_config.update({
            'task_name': task_name,
            'group_seed': group_seed,
            'env_id': env_id,
        })
        return {1: {'step_msg': f'reset-{len(self.reset_calls)}'}}, {'reset': True}


class FakeRolloutContext:
    def __init__(self):
        self.finalized_attempts = []
        self.reset_history_snapshot = None

    def record_transition(self, **kwargs):
        del kwargs

    def finalize_attempt(self, unity_ids):
        self.finalized_attempts.append(list(unity_ids))

    def take_finalized_attempts(self):
        return {}

    def on_reset(self, **kwargs):
        self.reset_history_snapshot = kwargs.get('history_snapshot')
        return kwargs['obs']

    def on_attempt_reset(self, **kwargs):
        return kwargs['obs']

    def finalize_obs(self, obs, rollout_done=None):
        del rollout_done
        return obs


def make_env(step_results, *, max_attempts=2, current_attempt_index=1):
    env = object.__new__(ArkEnv)
    env.cfg = {}
    env.sub_env = FakeSubEnv(step_results, max_attempts=max_attempts)
    env.rollout_ctx = FakeRolloutContext()
    env.hooks = SimpleNamespace(enabled=False)
    env._hook_text_max_chars = 6000
    env._hook_max_images_per_observation = 4
    env.shared_coordinator = None
    env.local_history_store = SimpleNamespace(sample_snapshot=lambda *args, **kwargs: {})
    env.rollout_started = True
    env.current_attempt_index = current_attempt_index
    env.max_attempts = max_attempts
    env.max_steps_per_attempt = 1
    env._selected_task_name = 'task-a'
    env._selected_rollout_group_seed = 123
    env._current_attempt_group_seed = 123
    env._attempt_group_seed_history = [123 for _ in range(current_attempt_index)]
    env._reroll_group_seed_on_same_task = False
    env._selected_env_id = 0
    env._selected_env_cfg = dict(env.sub_env.env_info_mgr.env_config)
    env._last_reset_plan = {}
    env._active_history_bucket_key = None
    env._rollout_finalized_attempts = {}
    env._publish_finalized_attempts = lambda finalized_attempts=None: None
    return env


class RolloutPromptTest(unittest.TestCase):
    def make_env(self, **runner_cfg):
        # Keep the real reset, prompt rendering and message assembly. Only the
        # task config and Unity observation are supplied by the fixture.
        sub = object.__new__(ArkSubEnv)
        sub.ml_unity_id_map = {1: 1}
        sub._transition_frames = {}
        sub.env_info_mgr = SimpleNamespace(
            reset=lambda **kwargs: None, system_prompt='SYS',
            env_config={
                'task_name': 'task-a', 'group_seed': 123, 'max_attempts': 5,
                'max_steps_per_attempt': 420,
                'env_wrapper_cfg': {'context_manager': {'messages': {
                    'enabled': True, 'append_only': True, 'return_mode': 'delta',
                    'only_return_messages': False,
                }}},
            },
        )

        def reset_observations():
            payload = sub._build_reset_obs_payload(
                '<task_prompt>Play every round.</task_prompt><reset_context>Ready</reset_context>'
            )
            return sub.get_empty_obs({1: payload}), {}

        sub._reset_prepared = reset_observations
        sub.step = lambda *args, **kwargs: (
            {1: {'step_msg': 'finished'}}, {1: 1.0}, {1: True, '__all__': True}, {},
        )
        with patch('agent_ark.ark_env.ark_env.ArkSubEnv', return_value=sub):
            return ArkEnv(runner_cfg)

    def assert_budget(self, env, obs, info, rounds):
        self.assertEqual(info['rollout']['max_attempts'], rounds)
        self.assertEqual(info['rollout']['max_rollout_steps'], rounds * 420)
        self.assertEqual(env._selected_env_cfg['max_attempts'], rounds)
        for text in (obs[1]['step_msg'], obs[1]['task_prompt'], json.dumps(obs[1]['messages'])):
            self.assertEqual(text.count('Play budget for this task:'), 1)
            self.assertIn(f'up to {rounds} game round', text)
            self.assertIn(f'at most {rounds * 420} operation step', text)
            self.assertEqual('Earlier successful game rounds' in text, rounds > 1)
        self.assertEqual(obs[1]['reset_context'], 'Ready')

    def test_case_budget_matches_messages_and_terminal_boundary_without_leaking(self):
        env = self.make_env()
        for override, rounds in ((1, 1), (3, 3), (None, 5)):
            with self.subTest(override=override):
                obs, info = env.reset(task_name='task-a', max_attempts=override)
                self.assert_budget(env, obs, info, rounds)
                for index in range(1, rounds + 1):
                    obs, _, done, info = env.step({1: 'finish'})
                    self.assertEqual(done['__all__'], index == rounds)
                    if index < rounds:
                        self.assertIn(f'up to {rounds} game round', obs[1]['task_prompt'])
                        self.assertNotIn('Play budget for this task:', json.dumps(obs[1]['messages']))
                self.assertEqual(env.sub_env.env_info_mgr.env_config['max_attempts'], 5)

    def test_case_takes_precedence_over_runner_including_resumed_attempt(self):
        env = self.make_env(max_attempts=2)
        obs, info = env.reset(task_name='task-a', max_attempts=7, start_attempt_index=3)
        self.assert_budget(env, obs, info, 7)
        obs, info = env.reset(task_name='task-a')
        self.assert_budget(env, obs, info, 2)


class ArkEnvRolloutSemanticsTest(unittest.TestCase):
    def test_prefix_audit_omits_post_boundary_auto_reset_observation(self):
        env = make_env([
            ({1: {'step_msg': 'attempt-1-terminal'}}, {1: 1.0}, {1: True, '__all__': True}, {}),
        ], max_attempts=2)
        obs, reward, done, info = env.step({1: '<tool_call>{}</tool_call>'})
        # Exercise the actual ArkEnv boundary: index still names attempt 1,
        # while the returned observation and reset metadata name attempt 2.
        self.assertEqual(info['attempt']['index'], 1)
        self.assertEqual(info['attempt']['next_index'], 2)
        self.assertEqual(obs[1]['step_msg'], 'reset-1')
        trace = {'1': {'action_extracted': '<tool_call>{}</tool_call>', 'model_requests': [
            {'purpose': 'action', 'request_messages': [{'role': 'user', 'content': 'before-action'}]}]}}
        result = {'steps': [{
            'turn_index': 0, 'reward_total': 1.0, 'reward_by_agent': reward, 'done': done,
            'info': info, 'raw_response_by_agent': trace, 'step_messages': collect_step_messages(obs),
        }, {'turn_index': 1, 'info': {'attempt': {'index': 2}},
            'raw_response_by_agent': {'1': {'assistant_raw': 'LATER_ATTEMPT_DECISION'}}}]}
        original = deepcopy(result)
        kwargs = {
            'result': result, 'case': {'case_id': 'prefix-boundary', 'task_name': 'task-a', 'group_seed': 123},
            'model_runtime': {'name': 'model'},
            'history_snapshot': {1: [[{'next_obs': {'step_msg': 'attempt-1-terminal'}}], []]},
        }
        record = build_eval_trajectory_record(**kwargs, prefix_attempts=1)
        saved = record['agent_trace']['steps']
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]['raw_response_by_agent'], trace)
        self.assertEqual(saved[0]['reward_by_agent'], reward)
        self.assertEqual(saved[0]['info']['attempt']['index'], 1)
        self.assertTrue(saved[0]['info']['attempt']['done'])
        self.assertNotIn('step_messages', saved[0])
        self.assertNotIn('next_index', saved[0]['info']['attempt'])
        self.assertNotIn('next_attempt_group_seed', saved[0]['info']['attempt'])
        self.assertNotIn('rollout', saved[0]['info'])
        self.assertNotIn('sub_env', saved[0]['info'])
        self.assertNotIn('reset-1', json.dumps(record['agent_trace']))
        self.assertNotIn('LATER_ATTEMPT_DECISION', json.dumps(record['agent_trace']))
        self.assertEqual(result, original)
        # Full archival traces still retain the exact original action results.
        full = build_eval_trajectory_record(**kwargs, prefix_attempts=None)
        self.assertEqual(full['agent_trace']['steps'], original['steps'])

    def test_realtime_success_uses_terminal_reward_instead_of_background_shaping_sum(self):
        for cumulative_reward, terminal_reward, success in ((5.0, -1.0, False), (-2.0, 1.0, True)):
            with self.subTest(cumulative_reward=cumulative_reward, terminal_reward=terminal_reward):
                metadata = {'terminal_reward': terminal_reward, 'terminal': True}
                env = make_env([
                    ({1: {'step_msg': 'terminal', 'realtime': metadata}},
                     {1: cumulative_reward}, {1: True, '__all__': True}, {'realtime': metadata}),
                ], max_attempts=1)
                _, reward, _, info = env.step({1: 'action'})
                self.assertEqual(reward[1], cumulative_reward)
                self.assertEqual(info['rollout']['success'], success)

    def test_intermediate_success_auto_resets_instead_of_terminating_rollout(self):
        env = make_env([
            ({1: {'step_msg': 'attempt-1-done'}}, {1: 1.0}, {1: True, '__all__': True}, {}),
        ], max_attempts=2)

        obs, reward, done, info = env.step({1: '<tool_call>{}</tool_call>'})

        self.assertEqual(obs[1]['step_msg'], 'reset-1')
        self.assertEqual(reward, {1: 1.0})
        self.assertEqual(done, {1: False, '__all__': False})
        self.assertTrue(info['attempt']['done'])
        self.assertTrue(info['attempt']['success'])
        self.assertTrue(info['attempt']['auto_reset'])
        self.assertFalse(info['rollout']['success'])
        self.assertFalse(info['rollout']['truncated'])
        self.assertEqual(info['rollout']['current_attempt_index'], 2)
        self.assertEqual(env.current_attempt_index, 2)
        self.assertTrue(env.rollout_started)
        self.assertEqual(len(env.sub_env.reset_calls), 1)

    def test_final_success_terminates_rollout(self):
        env = make_env([
            ({1: {'step_msg': 'attempt-2-done'}}, {1: 1.0}, {1: True, '__all__': True}, {}),
        ], max_attempts=2, current_attempt_index=2)

        _, _, done, info = env.step({1: '<tool_call>{}</tool_call>'})

        self.assertEqual(done, {1: True, '__all__': True})
        self.assertTrue(info['attempt']['success'])
        self.assertTrue(info['rollout']['success'])
        self.assertFalse(info['rollout']['truncated'])
        self.assertFalse(env.rollout_started)
        self.assertEqual(len(env.sub_env.reset_calls), 0)

    def test_final_failure_truncates_rollout(self):
        env = make_env([
            ({1: {'step_msg': 'attempt-2-done'}}, {1: 0.25}, {1: True, '__all__': True}, {}),
        ], max_attempts=2, current_attempt_index=2)

        _, _, done, info = env.step({1: '<tool_call>{}</tool_call>'})
        self.assertEqual(done, {1: True, '__all__': True})
        self.assertFalse(info['attempt']['success'])
        self.assertFalse(info['rollout']['success'])
        self.assertTrue(info['rollout']['truncated'])
        self.assertFalse(env.rollout_started)
        self.assertEqual(len(env.sub_env.reset_calls), 0)

    def test_max_attempts_one_keeps_success_terminal(self):
        env = make_env([
            ({1: {'step_msg': 'attempt-1-done'}}, {1: 1.0}, {1: True, '__all__': True}, {}),
        ], max_attempts=1)

        _, _, done, info = env.step({1: '<tool_call>{}</tool_call>'})

        self.assertEqual(done, {1: True, '__all__': True})
        self.assertTrue(info['rollout']['success'])
        self.assertFalse(info['rollout']['truncated'])
        self.assertEqual(len(env.sub_env.reset_calls), 0)

    def test_reset_can_start_from_loaded_attempt_prefix(self):
        env = make_env([], max_attempts=5)

        obs, info = env.reset(
            task_name='task-a',
            group_seed=123,
            env_id=0,
            history_snapshot={1: [[{'action': 'a1'}], [{'action': 'a2'}]]},
            max_attempts=5,
            start_attempt_index=3,
        )

        self.assertEqual(env.current_attempt_index, 3)
        self.assertEqual(info['attempt']['index'], 3)
        self.assertTrue(info['rollout']['history_snapshot_seeded'])
        self.assertEqual(info['rollout']['current_attempt_index'], 3)
        self.assertEqual(obs[1]['step_msg'], 'reset-2')
        self.assertEqual(len(env.sub_env.reset_calls), 2)
        self.assertEqual(env.rollout_ctx.reset_history_snapshot[1][1][0]['action'], 'a2')


class EvalAttemptSummaryTest(unittest.TestCase):
    def test_summary_scores_final_attempt_and_keeps_ever_success_diagnostics(self):
        summary = summarize_attempt_rewards([
            {
                'reward_total': 1.0,
                'info': {'attempt': {'index': 1, 'done': True, 'success': True, 'auto_reset': True}},
            },
            {
                'reward_total': 0.25,
                'info': {'attempt': {'index': 2, 'done': True, 'success': False, 'auto_reset': False}},
            },
        ])

        self.assertEqual(summary['last_attempt_index'], 2)
        self.assertEqual(summary['last_attempt_reward'], 0.25)
        self.assertEqual(summary['best_attempt_reward'], 1.0)
        self.assertFalse(summary['final_attempt_success'])
        self.assertTrue(summary['ever_attempt_success'])
        self.assertEqual(summary['first_success_attempt_index'], 1)
        self.assertEqual(summary['success_attempt_count'], 1)


class ArkSubEnvReuseTest(unittest.TestCase):
    def _make_sub_env(self, *, recreate=None, width=128, height=128, last_resolution=(64, 64)):
        sub_env = object.__new__(ArkSubEnv)
        sub_env.env = object()
        sub_env.cfg = {}
        sub_env._last_env_resolution = last_resolution
        wrapper_cfg = {}
        if recreate is not None:
            wrapper_cfg['recreate_unity_on_resolution_change'] = recreate
        sub_env.env_info_mgr = SimpleNamespace(
            env_config={
                'width': width,
                'height': height,
                'env_wrapper_cfg': wrapper_cfg,
            }
        )
        return sub_env

    def test_reuses_live_unity_env_when_resolution_is_stable(self):
        sub_env = self._make_sub_env(width=384, height=384, last_resolution=(384, 384))

        self.assertFalse(sub_env._should_recreate_env())

    def test_recreates_on_resolution_change_by_default(self):
        sub_env = self._make_sub_env()

        self.assertTrue(sub_env._should_recreate_env())

    def test_can_opt_into_resolution_change_recreate_for_compatibility(self):
        sub_env = self._make_sub_env(recreate=True)

        self.assertTrue(sub_env._should_recreate_env())

    def test_can_opt_out_of_resolution_change_recreate(self):
        sub_env = self._make_sub_env(recreate=False)

        self.assertFalse(sub_env._should_recreate_env())


if __name__ == '__main__':
    unittest.main()
