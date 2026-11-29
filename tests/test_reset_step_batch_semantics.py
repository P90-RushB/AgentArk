import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from agent_ark.ark_env.direct_env import EnvWrapper  # noqa: E402
from agent_ark.ark_env.ark_sub_env import ArkSubEnv  # noqa: E402


class FakeSteps:
    def __init__(self, agent_ids):
        self.agent_id = SimpleNamespace(tolist=lambda: list(agent_ids))
        self.agent_id_to_index = {
            int(agent_id): index for index, agent_id in enumerate(agent_ids)
        }

    def __len__(self):
        return len(self.agent_id_to_index)


class FakeUnityEnv:
    def __init__(self, step_batches):
        self.step_batches = list(step_batches)
        self.step_index = 0
        self.advance_count = 0

    def get_steps(self, behavior_name):
        return self.step_batches[self.step_index]

    def step(self):
        self.advance_count += 1
        if self.step_index + 1 < len(self.step_batches):
            self.step_index += 1


class FakeCodeActionChannel:
    def __init__(self, messages):
        self.messages = list(messages)
        self.clear_count = 0

    def get_step_msgs(self):
        return list(self.messages)

    def clear_step_msgs(self):
        self.clear_count += 1
        self.messages.clear()


class ResetStepBatchSemanticsTest(unittest.TestCase):
    def _build_wrapper(self, wrapper_type, *step_batches):
        wrapper = object.__new__(wrapper_type)
        wrapper.env_num = 1
        wrapper.behavior_name = 'test'
        wrapper.env = FakeUnityEnv(
            [(FakeSteps(decision_ids), FakeSteps(terminal_ids))
             for decision_ids, terminal_ids in step_batches]
        )
        wrapper.code_act_channels = [FakeCodeActionChannel(['<task_prompt>ready</task_prompt>'])]
        wrapper._filter_task_prompt_language = lambda message: message
        return wrapper

    def test_complete_decision_batch_accepts_residual_terminal_for_both_wrappers(self):
        for wrapper_type in (EnvWrapper, ArkSubEnv):
            with self.subTest(wrapper_type=wrapper_type.__name__):
                wrapper = self._build_wrapper(wrapper_type, ([101], [99]))

                prompt = wrapper_type._get_task_prompt_after_reset(wrapper)

                self.assertEqual(prompt, {0: '<task_prompt>ready</task_prompt>'})
                self.assertEqual(wrapper.code_act_channels[0].clear_count, 1)
                self.assertEqual(wrapper.env.advance_count, 0)

    def test_terminal_only_batch_is_drained_until_new_decision_arrives(self):
        for wrapper_type in (EnvWrapper, ArkSubEnv):
            with self.subTest(wrapper_type=wrapper_type.__name__):
                wrapper = self._build_wrapper(
                    wrapper_type,
                    ([], [99]),
                    ([101], []),
                )

                prompt = wrapper_type._get_task_prompt_after_reset(wrapper)

                self.assertEqual(prompt, {0: '<task_prompt>ready</task_prompt>'})
                self.assertEqual(wrapper.env.advance_count, 1)

    def test_empty_terminal_batch_keeps_existing_reset_behavior(self):
        wrapper = self._build_wrapper(EnvWrapper, ([101], []))

        prompt = EnvWrapper._get_task_prompt_after_reset(wrapper)

        self.assertEqual(prompt, {0: '<task_prompt>ready</task_prompt>'})

    def test_residual_terminal_does_not_hide_incomplete_new_decision_batch(self):
        wrapper = self._build_wrapper(EnvWrapper, ([], [99]))

        with self.assertRaisesRegex(AssertionError, 'did not produce a complete new decision batch'):
            EnvWrapper._await_reset_step_batch(wrapper, max_advance_steps=1)

        self.assertEqual(wrapper.env.advance_count, 1)

    def test_terminal_frame_keeps_action_feedback_and_omits_new_episode_prompt(self):
        wrapper = self._build_wrapper(ArkSubEnv, ([101], [99]))
        decision, terminal = wrapper.env.get_steps(wrapper.behavior_name)
        decision.reward = [0.0]
        terminal.reward = [1.0]
        terminal.interrupted = [False]
        wrapper.env.set_actions = Mock()
        wrapper.env_spec = Mock()
        wrapper.env_info_mgr = SimpleNamespace(env_config={})
        wrapper.ml_unity_id_map = {99: 0, 101: 1}
        wrapper.agent_done_dict = {99: False, 101: False}
        wrapper.image_channels = []
        wrapper.get_empty_obs = lambda agent_id_list: {agent_id: {'skip_infer': False} for agent_id in agent_id_list}
        wrapper._get_agent_visual_observations = lambda steps, agent_id: [agent_id]
        wrapper._attach_image_payloads_to_obs = Mock()
        wrapper.post_process_obs = lambda obs: obs
        wrapper._render_func_code_actions = lambda actions, **_: (actions, {})
        wrapper.send_code_act = Mock()
        reached = '<step_context>Exit reached.</step_context>'
        state = '<observation_context>Beyond the door.</observation_context>'
        prompt = '<task_prompt>Restart</task_prompt>\n<reset_context>At the start.</reset_context>'
        legacy_prompt = '<system_prompt>New run</system_prompt>'
        wrapper.code_act_channels = [
            FakeCodeActionChannel([reached, prompt, state, legacy_prompt]),
            FakeCodeActionChannel([prompt]),
        ]

        obs, reward, done, _ = wrapper.step({})

        self.assertEqual(obs[99]['step_msg'], [reached, state])
        self.assertEqual(obs[99]['vis'], [99])
        self.assertEqual(obs[101]['step_msg'], [prompt])
        self.assertEqual(reward, {99: 1.0, 101: 0.0})
        self.assertEqual(done, {99: True, 101: False, '__all__': False})


if __name__ == '__main__':
    unittest.main()
