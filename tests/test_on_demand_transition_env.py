import io
import json
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from mlagents_envs.base_env import DecisionSteps, TerminalSteps
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.exception import UnityWorkerInUseException
from mlagents_envs.side_channel.side_channel import IncomingMessage
from PIL import Image

from agent_ark.ark_env.ark_env import ArkEnv
from agent_ark.ark_env.ark_sub_env import ArkSubEnv
from agent_ark.ark_env.direct_env import EnvWrapper, _OnDemandFrameCommunicator, _OnDemandUnityEnvironment


def png(level):
    output = io.BytesIO()
    Image.new('RGB', (3, 2), (level, 1, 7)).save(output, format='PNG')
    return output.getvalue()


def image_message(agent_id, cameras):
    message = bytearray(struct.pack('<ii', agent_id, len(cameras)))
    for camera_index, frames in cameras.items():
        message.extend(struct.pack('<ii', camera_index, len(frames)))
        for frame in frames:
            message.extend(struct.pack('<iiii', 3, 2, 1, len(frame)))
            message.extend(frame)
    return IncomingMessage(bytes(message))


class UnityStub:
    def __init__(self, sub_env):
        self.sub_env = sub_env
        self.results = []
        self.reset_observations()

    @staticmethod
    def batches(decisions, terminals):
        def fields(agent_ids):
            count = len(agent_ids)
            return (
                [np.zeros((count, 2, 3, 3), dtype=np.float32) for _ in range(2)],
                np.ones(count, dtype=np.float32),
                np.array(agent_ids, dtype=np.int32),
                np.zeros(count, dtype=np.int32),
                np.zeros(count, dtype=np.float32),
            )

        obs, reward, agent_id, group_id, group_reward = fields(decisions)
        decision_steps = DecisionSteps(obs, reward, agent_id, None, group_id, group_reward)
        obs, reward, agent_id, group_id, group_reward = fields(terminals)
        terminal_steps = TerminalSteps(obs, reward, np.zeros(len(terminals), dtype=bool), agent_id, group_id, group_reward)
        return decision_steps, terminal_steps

    def reset_observations(self):
        self.current = self.batches([101, 202], [])

    def set_actions(self, behavior_name, count):
        self.sub_env.test_case.assertEqual(count, len(self.current[0]))

    def get_steps(self, behavior_name):
        return self.current

    def step(self):
        decisions, terminals, packets, messages = self.results.pop(0)
        self.current = self.batches(decisions, terminals)
        for channel_index, incoming in packets.items():
            self.sub_env.image_channels[channel_index].on_message_received(incoming)
        for channel_index, message in messages.items():
            self.sub_env.code_act_channels[channel_index].step_msgs.append(message)

    def close(self):
        pass


class OnDemandTransitionEnvTest(unittest.TestCase):
    def make_env(self, *, mode='on_demand', action_mode='code'):
        sub = ArkSubEnv.__new__(ArkSubEnv)
        sub.test_case = self
        sub.cfg = {}
        sub.env_num = 2
        sub.behavior_name = 'behavior'
        sub.env_info_mgr = SimpleNamespace(env_config={
            'task_name': 'video_task',
            'group_seed': 5,
            'env_id': 0,
            'max_attempts': 2,
            'max_steps_per_attempt': 5,
            'obs_mode': 'video',
            'capture_interval': 1,
            'action_mode': action_mode,
            'code_runtime': {
                'previous_action_policy': 'stop_at_step_boundary',
                'max_live_actions': 1,
                'max_source_bytes': 32768,
                'checkpoint_budget_per_callback': 1000,
            },
            'env_wrapper_cfg': {
                'video_frame_selection': mode,
                'context_manager': {
                    'history': {'max_history_attempts': 2},
                    'messages': {'enabled': True, 'include_images': True},
                },
            },
        })
        sub.env_info_mgr.reset = lambda **kwargs: None
        sub.env_spec = SimpleNamespace(
            action_spec=SimpleNamespace(empty_action=lambda count: count),
            observation_specs=[SimpleNamespace(shape=(2, 3, 3)) for _ in range(2)],
        )
        sub.code_act_channels = sub.get_code_act_channels()
        sub.image_channels = sub.get_image_channels()
        sub.raw_messages = []
        sub.raw_byte_channel = SimpleNamespace(send_raw_data=sub.raw_messages.append)
        sub.env = UnityStub(sub)
        sub._prepare_unity_for_reset = lambda: None

        def reset_observations():
            sub.ml_unity_id_map = {101: 0, 202: 1}
            sub.agent_done_dict = {101: False, 202: False}
            sub.env.reset_observations()
            reset_obs = sub.get_empty_obs(agent_id_list=[101, 202])
            for ml_id, observation in reset_obs.items():
                observation['vis'] = sub._get_agent_visual_observations(sub.env.current[0], ml_id)
            return sub.post_process_obs(reset_obs), {}

        sub._reset_started_unity_episode = reset_observations
        with patch('agent_ark.ark_env.ark_env.ArkSubEnv', return_value=sub):
            env = ArkEnv({})
        env.reset(task_name='video_task')
        return env, sub

    def test_capture_pauses_only_for_on_demand_empty_exchange(self):
        for mode in ('on_demand', 'decision_only'):
            with self.subTest(mode=mode):
                env, sub = self.make_env(mode=mode)
                capture_at_exchange = []
                exchange = sub.env.step

                def inspect_exchange():
                    capture_at_exchange.append([
                        json.loads(message.removeprefix(b'[env_params]'))['capture_interval']
                        for message in sub.raw_messages
                    ])
                    sub.raw_messages.clear()
                    exchange()

                sub.env.step = inspect_exchange
                sub.env.results.extend([([101, 202], [], {}, {}), ([101, 202], [], {}, {})])
                env.step({0: None, 1: None})
                env.step({0: 'valid source', 1: None})
                self.assertEqual(capture_at_exchange, [[0], [1]] if mode == 'on_demand' else [[], []])
                self.assertEqual(sub.env_info_mgr.env_config['capture_interval'], 1)

    def test_decision_frames_unchanged_and_raw_archive_has_no_decode(self):
        env, sub = self.make_env()
        frame_a, frame_b = png(7), png(9)
        sub.env.results.append(([101, 202], [], {0: image_message(0, {1: [frame_a, frame_b]})}, {}))
        with patch.object(sub, '_decode_image_payload_to_pil', side_effect=AssertionError('unexpected decode')):
            obs, reward, done, info = env.step({0: 'source text'})

        baseline, baseline_sub = self.make_env(mode='decision_only')
        baseline_sub.env.results.append(([101, 202], [], {0: image_message(0, {1: [frame_a, frame_b]})}, {}))
        baseline_obs, baseline_reward, baseline_done, baseline_info = baseline.step({0: 'source text'})
        self.assertIn('messages', obs[0])
        self.assertIn('history', obs[0])
        self.assertEqual(obs, baseline_obs)
        self.assertEqual((reward, done, info), (baseline_reward, baseline_done, baseline_info))
        self.assertEqual(baseline.take_transition_frames(), {})
        self.assertEqual(env.take_transition_frames(), {
            0: {'attempt': 1, 'step': 1, 'cameras': {1: (frame_a, frame_b)}},
        })
        self.assertEqual(env.take_transition_frames(), {})

    def test_rejected_missing_and_stale_packets_do_not_reappear(self):
        env, sub = self.make_env()
        frame = png(4)
        sub.image_channels[0].on_message_received(image_message(0, {0: [frame]}))
        sub.env.results.append(([101, 202], [], {1: image_message(1, {0: [frame]})}, {}))
        env.step({0: 'source text'})
        self.assertEqual(env.take_transition_frames(), {})

        sub.env.results.append(([101, 202], [], {
            0: image_message(0, {0: [frame]}),
            1: image_message(0, {0: [frame]}),
        }, {0: '[compile] invalid source'}))
        env.step({0: 'rejected source', 1: 'source text'})
        self.assertEqual(env.take_transition_frames(), {})

        sub.env.results.append(([101, 202], [], {0: image_message(0, {0: [frame]})}, {}))
        env.step({0: '  <code> </code>  '})
        self.assertEqual(env.take_transition_frames(), {})

    def test_func_render_failure_excludes_only_its_agent(self):
        env, sub = self.make_env(action_mode='func')

        def render(unity_id, text):
            if text == 'invalid call':
                raise ValueError('invalid call')
            return 'rendered source'

        sub._render_func_wrapper = render
        frame_a, frame_b = png(2), png(3)
        sub.env.results.append(([101, 202], [], {
            0: image_message(0, {0: [frame_a]}),
            1: image_message(1, {0: [frame_b]}),
        }, {}))
        _, _, _, info = env.step({0: 'invalid call', 1: 'valid call'})
        self.assertIn(101, info['sub_env']['step']['func_render_errors'])
        self.assertEqual(env.take_transition_frames(), {
            1: {'attempt': 1, 'step': 1, 'cameras': {0: (frame_b,)}},
        })

    def test_parallel_terminal_frames_keep_their_action_attempt_across_auto_reset(self):
        env, sub = self.make_env()
        first, second, third = png(21), png(22), png(23)
        sub.env.results.extend([
            ([202], [101], {0: image_message(0, {0: [first]})}, {}),
            ([], [202], {0: image_message(0, {0: [first]}), 1: image_message(1, {1: [second]})}, {}),
            ([101, 202], [], {0: image_message(0, {0: [third]})}, {}),
        ])
        env.step({0: 'first source', 1: 'source text'})
        self.assertEqual(env.take_transition_frames(), {
            0: {'attempt': 1, 'step': 1, 'cameras': {0: (first,)}},
        })
        _, _, _, info = env.step({0: 'ineligible source', 1: 'second source'})
        self.assertTrue(info['attempt']['auto_reset'])
        self.assertEqual(env.take_transition_frames(), {
            1: {'attempt': 1, 'step': 2, 'cameras': {1: (second,)}},
        })
        env.step({0: 'third source'})
        self.assertEqual(env.take_transition_frames(), {
            0: {'attempt': 2, 'step': 1, 'cameras': {0: (third,)}},
        })

    def test_archive_limits_and_retains_temporal_order(self):
        env, sub = self.make_env()
        frames = [png(index) for index in range(36)]
        sub.env.results.append(([101, 202], [], {0: image_message(0, {
            0: [b'invalid PNG', *frames],
            9: [frames[0]],
        })}, {}))
        env.step({0: 'source text'})
        cameras = env.take_transition_frames()[0]['cameras']
        self.assertEqual(set(cameras), {0})
        self.assertEqual(len(cameras[0]), 24)
        self.assertEqual((cameras[0][0], cameras[0][-1]), (frames[0], frames[-1]))
        self.assertEqual(list(cameras[0]), sorted(cameras[0], key=frames.index))

        budget = 5 * len(frames[0])
        sub.env.results.append(([101, 202], [], {0: image_message(0, {0: frames, 1: frames})}, {}))
        with patch.object(EnvWrapper, '_MAX_TRANSITION_FRAME_BYTES', budget):
            env.step({0: 'source text'})
        cameras = env.take_transition_frames()[0]['cameras']
        self.assertEqual(set(cameras), {0, 1})
        self.assertLessEqual(sum(len(frame) for clip in cameras.values() for frame in clip), budget)

    def test_clears_archive_on_next_step_explicit_reset_and_close(self):
        env, sub = self.make_env()
        frame = png(8)

        def valid_step():
            sub.env.results.append(([101, 202], [], {0: image_message(0, {0: [frame]})}, {}))
            env.step({0: 'source text'})

        valid_step()
        sub.env.results.append(([101, 202], [], {}, {}))
        env.step({})
        self.assertEqual(env.take_transition_frames(), {})

        valid_step()
        env.reset(task_name='video_task')
        self.assertEqual(env.take_transition_frames(), {})

        valid_step()
        env.close()
        self.assertEqual(env.take_transition_frames(), {})

    def test_on_demand_requires_video_mode(self):
        with self.assertRaisesRegex(ValueError, 'requires obs_mode=video'):
            EnvWrapper._build_unity_env_params_payload({
                'obs_mode': 'decision',
                'env_wrapper_cfg': {'video_frame_selection': 'on_demand'},
            })

    def test_on_demand_requires_positive_integer_capture_interval(self):
        config = {'obs_mode': 'video', 'env_wrapper_cfg': {'video_frame_selection': 'on_demand'}}
        for invalid in (None, 0, -1, True, 1.5, '1', 2**31):
            with self.subTest(interval=invalid):
                effective = config if invalid is None else dict(config, capture_interval=invalid)
                with self.assertRaisesRegex(ValueError, 'positive .* capture_interval'):
                    EnvWrapper._build_unity_env_params_payload(effective)
        self.assertEqual(EnvWrapper._build_unity_env_params_payload(dict(config, capture_interval=2))['capture_interval'], 2)

    def test_on_demand_rejects_warmup_and_realtime_before_unity_reset(self):
        env, sub = self.make_env()
        config = sub.env_info_mgr.env_config
        config['env_wrapper_cfg']['initial_observation'] = {'enabled': True}
        with patch.object(sub, '_prepare_unity_for_reset') as prepare:
            with self.assertRaisesRegex(ValueError, 'initial_observation warmup'):
                env.reset(task_name='video_task')
            config['env_wrapper_cfg']['initial_observation']['enabled'] = False
            config['execution_mode'] = 'realtime'
            with self.assertRaisesRegex(ValueError, 'requires execution_mode=sync'):
                env.reset(task_name='video_task')
            prepare.assert_not_called()

    def test_legacy_selectors_keep_capture_defaults_and_warmup(self):
        config = {
            'obs_mode': 'video',
            'env_wrapper_cfg': {
                'video_frame_selection': 'transition_and_decision',
                'initial_observation': {'enabled': True, 'no_action_decision_steps': 2},
            },
        }
        self.assertEqual(EnvWrapper._build_unity_env_params_payload(config)['initial_observation_no_action_steps'], 2)
        env, sub = self.make_env(mode='decision_only')
        sub.env_info_mgr.env_config.update({
            'obs_mode': 'decision',
            'capture_interval': 0,
            'env_wrapper_cfg': {'video_frame_selection': 'legacy ignored value'},
        })
        obs, _ = env.reset(task_name='video_task')
        self.assertEqual([len(frames) for frames in obs[0]['vis']], [1, 1])


class OnDemandTransportTest(unittest.TestCase):
    def test_receive_limit_is_local_to_on_demand_communicator(self):
        self.assertIsNot(UnityEnvironment._get_communicator, _OnDemandUnityEnvironment._get_communicator)
        module = 'agent_ark.ark_env.direct_env'
        with (
            patch(f'{module}.grpc.server') as grpc_server,
            patch(f'{module}.UnityToExternalServicerImplementation') as servicer,
            patch(f'{module}.add_UnityToExternalProtoServicer_to_server') as register,
            patch.object(_OnDemandFrameCommunicator, 'check_port') as check_port,
        ):
            communicator = _OnDemandUnityEnvironment._get_communicator(2, 5500, 3)
            self.assertIsInstance(communicator, _OnDemandFrameCommunicator)
            self.assertEqual(communicator.timeout_wait, 3)
            self.assertTrue(communicator.is_open)
            check_port.assert_called_once_with(5502)
            register.assert_called_once_with(servicer.return_value, grpc_server.return_value)
            grpc_server.return_value.add_insecure_port.assert_called_once_with('[::]:5502')
            grpc_server.return_value.start.assert_called_once_with()
            self.assertEqual(dict(grpc_server.call_args.kwargs['options']), {
                'grpc.so_reuseport': 1, 'grpc.max_receive_message_length': 32 * 1024 * 1024,
            })

            grpc_server.side_effect = RuntimeError('gRPC startup failure')
            with self.assertRaises(UnityWorkerInUseException):
                _OnDemandUnityEnvironment._get_communicator(2, 5500, 3)

    def test_task_switch_recreates_transport_at_the_same_resolution(self):
        for wrapper_type in (ArkSubEnv, EnvWrapper):
            with self.subTest(wrapper=wrapper_type.__name__):
                env = wrapper_type.__new__(wrapper_type)
                additional_args = ['-logFile', 'player.log', '-force-d3d11']
                env.cfg = {
                    'env_path': 'agentark.exe',
                    'base_port': 5520,
                    'auto_port_scan': False,
                    'recreate_unity_on_resolution_change': False,
                    'additional_args': additional_args,
                }
                config = {'width': 960, 'height': 720, 'env_wrapper_cfg': {}}
                env.env_info_mgr = SimpleNamespace(
                    env_config=config, set_engine_para=lambda channel: None, set_env_para=lambda channel: None,
                )
                env._get_task_prompt_after_reset = lambda: {}
                env._refresh_code_wrappers_from_task_prompt = lambda: None

                module = wrapper_type.__module__
                with (
                    patch(f'{module}.UnityEnvironment') as stock,
                    patch(f'{module}._OnDemandUnityEnvironment') as on_demand,
                ):
                    for constructor in (stock, on_demand):
                        constructor.return_value.behavior_specs = {'behavior': object()}
                    env.start_unity_env()
                    self.assertIs(env.env, stock.return_value)
                    self.assertEqual(stock.call_args.kwargs['additional_args'], additional_args)
                    self.assertFalse(env._should_recreate_env())

                    config['env_wrapper_cfg']['video_frame_selection'] = 'on_demand'
                    self.assertTrue(env._should_recreate_env())
                    env.start_unity_env()
                    self.assertIs(env.env, on_demand.return_value)
                    self.assertEqual(on_demand.call_args.kwargs['additional_args'], additional_args)
                    self.assertFalse(env._should_recreate_env())
                    self.assertEqual(on_demand.call_args.kwargs['base_port'], stock.call_args.kwargs['base_port'])

                    config['env_wrapper_cfg']['video_frame_selection'] = 'transition_and_decision'
                    self.assertTrue(env._should_recreate_env())


if __name__ == '__main__':
    unittest.main()
