import io
import json
import struct
import subprocess
import unittest
from base64 import b64decode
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
from agent_ark.ark_env.transition_result import _find_ffmpeg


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

    def test_same_seed_auto_reset_keeps_on_demand_decision_images_in_messages(self):
        for mode in ('on_demand', 'decision_only'):
            with self.subTest(mode=mode):
                env, sub = self.make_env(mode=mode)
                process = png(23)
                sub.env.results.append(([], [101, 202], {0: image_message(0, {0: [process]})}, {}))
                exchange = sub.env.step

                def failing_step():
                    exchange()
                    terminal = sub.env.current[1]
                    terminal.reward[:] = 0
                    terminal.obs[0][:] = 0.5
                    terminal.obs[1][:] = 0.75

                with patch.object(sub.env, 'step', side_effect=failing_step):
                    obs, _, done, info = env.step({0: 'source text'})
                self.assertTrue(info['attempt']['auto_reset'])
                self.assertFalse(info['attempt']['success'])
                self.assertFalse(done['__all__'])
                self.assertEqual(info['attempt']['attempt_group_seed'], info['attempt']['next_attempt_group_seed'])

                parts = obs[0]['messages'][-1]['content']
                text = '\n'.join(part['text'] for part in parts if part['type'] == 'text')
                colors = []
                for part in parts:
                    if part['type'] == 'image_url':
                        png_bytes = b64decode(part['image_url']['url'].split(',', 1)[1])
                        with Image.open(io.BytesIO(png_bytes)) as image:
                            colors.append(image.getpixel((0, 0)))
                self.assertEqual(colors[:2], [(127, 127, 127), (191, 191, 191)])
                if mode == 'on_demand':
                    self.assertIn('Terminal observation image(s):', text)
                    self.assertIn('New attempt observation image(s):', text)
                    self.assertEqual(colors[2:], [(0, 0, 0), (0, 0, 0)])
                    self.assertEqual(env.take_transition_frames(), {
                        0: {'attempt': 1, 'step': 1, 'cameras': {0: (process,)}},
                    })
                else:
                    self.assertIn('uses the same task seed', text)
                    self.assertEqual(colors[2:], [])
                    self.assertEqual(env.take_transition_frames(), {})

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

    def test_step_with_video_has_actual_terminal_images_before_auto_reset(self):
        env, sub = self.make_env()
        frames = [png(value) for value in range(15, 20)]
        sub.env.results.append(([], [101, 202], {
            0: image_message(0, {0: frames, 1: frames}),
        }, {}))
        exchange = sub.env.step

        def terminal_with_nonzero_images():
            exchange()
            sub.env.current[1].obs[0][:] = 0.5
            sub.env.current[1].obs[1][:] = 0.75

        with patch.object(sub.env, 'step', side_effect=terminal_with_nonzero_images) as engine_step:
            result = env.step_with_video({0: 'source text'}, camera_ids=[1, 0], frame_stride=3)
        engine_step.assert_called_once_with()
        self.assertEqual(sub.env.results, [])
        self.assertTrue(result.info['attempt']['auto_reset'])
        self.assertFalse(result.done['__all__'])
        self.assertEqual(result.reward[0], 1)
        transition = result.transitions[0]
        self.assertEqual((transition.attempt, transition.step), (1, 1))
        self.assertEqual(list(transition.last), [1, 0])
        self.assertEqual(list(transition.frames), [1, 0])
        self.assertEqual(transition.frames[0], (frames[0], frames[3], frames[-1]))
        self.assertEqual(transition.last[0].getpixel((0, 0)), (127, 127, 127))
        self.assertEqual(transition.last[1].getpixel((0, 0)), (191, 191, 191))
        self.assertEqual(result.obs[0]['vis'][0][-1].getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(result.transitions[1].frames, {})
        raw = env.take_transition_frames()
        self.assertEqual(raw[0]['cameras'][0], tuple(frames))
        raw[0]['cameras'].clear()
        env.reset(task_name='video_task')
        self.assertEqual(transition.frames[0], (frames[0], frames[3], frames[-1]))

    def test_step_with_video_returns_owned_last_when_action_is_rejected(self):
        env, sub = self.make_env()
        sub.env.results.append(([101, 202], [], {0: image_message(0, {0: [png(5)]})}, {
            0: '[compile] invalid source',
        }))
        result = env.step_with_video({0: 'rejected source'}, video='none', camera_ids=[0])
        transition = result.transitions[0]
        self.assertEqual(transition.frames, {})
        self.assertEqual(transition.mp4, {})
        transition.last[0].putpixel((0, 0), (255, 0, 0))
        self.assertEqual(result.obs[0]['vis'][0][-1].getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(env.take_transition_frames(), {})

    def test_step_with_video_keeps_fresh_final_images_for_done_on_script_error(self):
        env, sub = self.make_env()
        sub.env_info_mgr.env_config['done_on_script_error'] = True
        sub.env.results.append(([101, 202], [], {0: image_message(0, {0: [png(5)]})}, {
            0: '[compile] invalid source',
        }))
        result = env.step_with_video({0: 'rejected source'}, camera_ids=[0])
        self.assertTrue(result.obs[0]['skip_infer'])
        self.assertEqual(list(result.transitions[0].last), [0])
        self.assertEqual(result.transitions[0].frames, {})
        self.assertEqual(env.take_transition_frames(), {})

        sub.env.results.append(([101, 202], [], {}, {}))
        result = env.step_with_video({1: 'valid source'}, camera_ids=[0])
        self.assertNotIn(0, result.transitions)
        self.assertIn(1, result.transitions)

    def test_step_with_video_validates_options_before_unity_step(self):
        env, sub = self.make_env()
        for options in (
            {'video': 'jpeg'}, {'camera_ids': {0}}, {'camera_ids': [0, 0]}, {'camera_ids': [2]},
            {'camera_ids': [True]}, {'frame_stride': False}, {'frame_stride': 0}, {'playback_fps': 12},
            {'video': 'mp4', 'playback_fps': float('nan')}, {'video': 'mp4', 'playback_fps': 61},
        ):
            with self.subTest(options=options), patch.object(sub.env, 'step') as engine_step:
                with self.assertRaises(ValueError):
                    env.step_with_video({0: 'source text'}, **options)
                engine_step.assert_not_called()
        with (
            patch.object(sub.env, 'step') as engine_step,
            patch('agent_ark.ark_env.transition_result.shutil.which', return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, 'requires ffmpeg'):
                env.step_with_video({0: 'source text'}, video='mp4')
            engine_step.assert_not_called()

    def test_step_with_video_preserves_legacy_visuals_and_reports_clip_encoder_errors(self):
        env, sub = self.make_env(mode='decision_only')
        sub.env.results.append(([101, 202], [], {0: image_message(0, {0: [png(9)]})}, {}))
        result = env.step_with_video({0: 'source text'})
        self.assertEqual([len(camera) for camera in result.obs[0]['vis']], [1, 1])
        self.assertEqual(len(result.transitions[0].last), 2)
        self.assertEqual(result.transitions[0].frames, {})
        self.assertEqual(env.take_transition_frames(), {})

        env, sub = self.make_env(mode='transition_only')
        with patch.object(sub.env, 'step') as engine_step:
            with self.assertRaisesRegex(ValueError, 'actual final decision images'):
                env.step_with_video({0: 'source text'})
            engine_step.assert_not_called()

        env, sub = self.make_env()
        frame = png(10)
        sub.env.results.append(([101, 202], [], {0: image_message(0, {0: [frame]})}, {}))
        with (
            patch('agent_ark.ark_env.transition_result._find_ffmpeg', return_value='ffmpeg-test'),
            patch('agent_ark.ark_env.transition_result._encode_mp4', side_effect=subprocess.TimeoutExpired('ffmpeg-test', 1)),
        ):
            result = env.step_with_video({0: 'source text'}, video='both', playback_fps=8)
        self.assertFalse(result.done['__all__'])
        self.assertEqual(result.transitions[0].frames, {0: (frame,)})
        self.assertEqual(result.transitions[0].playback_fps, 8)
        self.assertEqual(result.transitions[0].video_errors, {0: 'encode_timeout'})
        self.assertEqual(result.transitions[0].mp4, {})

    def test_step_with_video_mp4_contains_frames_in_order(self):
        try:
            ffmpeg = _find_ffmpeg()
        except RuntimeError:
            self.skipTest('optional FFmpeg executable is unavailable')
        encoders = subprocess.check_output([ffmpeg, '-hide_banner', '-encoders'], stderr=subprocess.DEVNULL, timeout=5)
        if b'libx264' not in encoders:
            self.skipTest('optional FFmpeg executable does not have libx264')

        env, sub = self.make_env()
        frames = [png(value) for value in (40, 80, 120)]
        sub.env.results.append(([101, 202], [], {0: image_message(0, {1: frames})}, {}))
        result = env.step_with_video({0: 'source text'}, video='mp4', camera_ids=[1], playback_fps=8)
        transition = result.transitions[0]
        self.assertEqual(transition.video_errors, {})
        self.assertEqual(transition.frames, {})
        self.assertEqual(transition.playback_fps, 8)
        self.assertEqual(list(transition.mp4), [1])
        rgb = subprocess.run(
            [ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'mp4', '-i', 'pipe:0',
             '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
            input=transition.mp4[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=5,
        ).stdout
        frame_bytes = 4 * 2 * 3  # The encoder pads odd widths for yuv420p.
        reds = list(rgb[::frame_bytes])
        self.assertEqual(len(rgb), 3 * frame_bytes)
        self.assertLess(reds[0], reds[1])
        self.assertLess(reds[1], reds[2])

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

    def test_on_demand_rejects_warmup_and_realtime_video_mode_before_unity_reset(self):
        env, sub = self.make_env()
        config = sub.env_info_mgr.env_config
        config['env_wrapper_cfg']['initial_observation'] = {'enabled': True}
        with patch.object(sub, '_prepare_unity_for_reset') as prepare:
            with self.assertRaisesRegex(ValueError, 'initial_observation warmup'):
                env.reset(task_name='video_task')
            config['env_wrapper_cfg']['initial_observation']['enabled'] = False
            config['execution_mode'] = 'realtime'
            with self.assertRaisesRegex(ValueError, 'requires obs_mode=decision'):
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
