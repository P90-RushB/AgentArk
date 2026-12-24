import sys
import json
import numpy as np
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from agent_ark.ark_env.realtime import (
    RealtimeWorker, _CameraSnapshot, _RealtimeWindow, _SnapshotHistory,
    execution_mode, validate_realtime_config, materialize_realtime_config,
)
from agent_ark.ark_env.realtime_replay import clock
from agent_ark.ark_env.realtime_replay_v2 import RealtimeTapeRecorder, validate_replay_v2
from agent_ark.ark_env.direct_env import EnvInfoManager, EnvWrapper
from agent_ark.ark_env.transition_result import _VideoOptions, capture_transitions, encode_realtime_window
from agent_ark.side_channels.agent_raw_bytes_channel import AgentRawBytesChannel


def realtime_config(**overrides):
    config = {
        'execution_mode': 'realtime', 'num_parallel_envs': 1, 'obs_mode': 'decision',
        'engine_para': {'time_scale': 1},
        'realtime': {'transport_interval_seconds': 0.1, 'max_episode_sim_seconds': 30},
    }
    config.update(overrides)
    return config


class FakeTransport:
    def __init__(self, *, terminal_at=None, deferred_ack=False, camera_size=None):
        self.owner_ids = []
        self.reset_count = 0
        self.tick_count = 0
        self.logical_actions = 0
        self.commands = []
        self.terminal_at = terminal_at
        self.deferred_ack = deferred_ack
        self.camera_size = camera_size
        self.pending = None
        self.closed = False
        self.mode = 'realtime'
        self._last_seq = 0
        self._applied_seq = 0
        self.terminal_event = threading.Event()

    def _owner(self):
        self.owner_ids.append(threading.get_ident())

    def reset(self, *, mode='realtime', frame_history=False, **kwargs):
        self._owner()
        self.mode = mode
        self.reset_count += 1
        self.tick_count = 0
        self.logical_actions = 0
        self._last_seq = self._applied_seq = 0
        self.pending = None
        if mode == 'sync':
            return {0: {}}, {'_realtime_worker_sync': True}
        return self.result()[0], {'realtime': self.metadata(), '_realtime_worker_frame_history': frame_history}

    def metadata(self):
        return {
            'protocol_version': 1, 'episode_epoch': f'episode-{self.reset_count}',
            'observation_seq': self.tick_count, 'simulation_tick': self.tick_count,
            'simulation_time': self.tick_count * 0.1, 'logical_actions': self.logical_actions,
            'last_command_seq': self._last_seq, 'last_applied_command_seq': self._applied_seq,
            'command_status': 'applied' if self._applied_seq else 'idle',
            'terminal': self.terminal_at is not None and self.tick_count >= self.terminal_at,
            'terminal_reward': -1.0,
        }

    def result(self):
        meta = self.metadata()
        observation = {'realtime': meta, 'step_msg': [f'tick-{self.tick_count}']}
        if self.camera_size:
            observation['vis'] = [
                [Image.new('RGB', self.camera_size, (self.tick_count % 256, camera, 0))]
                for camera in range(2)
            ]
        return ({0: observation},
                {0: -1.0 if meta['terminal'] else 0.25},
                {0: meta['terminal'], '__all__': meta['terminal']},
                {'truncated': {}, 'realtime': meta})

    def tick(self, command):
        self._owner()
        time.sleep(0.005)
        self.tick_count += 1
        previous = self.pending
        if command is not None:
            self.commands.append(deepcopy(command))
            if self.deferred_ack:
                self.pending = command
            else:
                previous = command
        if previous is not None:
            self._last_seq = self._applied_seq = previous['command_seq']
            self.logical_actions += 1
            self.pending = None
        result = self.result()
        if result[2]['__all__']:
            self.terminal_event.set()
        return result

    def sync_step(self, actions, info=None):
        self._owner()
        self.tick_count += 1
        return {0: {'action': actions}}, {0: 0.0}, {'__all__': False}, info

    def close(self):
        self._owner()
        self.closed = True


class FastReplayTransport(FakeTransport):
    def __init__(self, *, supported=True, fast_version=2):
        super().__init__()
        self.supported = supported
        self.fast_version = fast_version

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.mode == 'realtime':
            info['_realtime_worker_fast_version'] = self.fast_version
            info['_realtime_worker_fast_interval'] = 0.1
        return obs, info

    def metadata(self):
        meta = super().metadata()
        meta['observation_seq'] += 1
        if self.supported:
            meta['last_applied_command_tick'] = self._applied_seq
        meta['fast_policy'] = {
            'version': self.fast_version, 'fixed_delta_seconds': 0.02, 'max_deadline_ticks': 60,
            'camera_ids': [], 'fields': {}, 'values': {}, 'sample_valid': True,
            'action_open': False, 'dispatch_seq': self._applied_seq,
            'dispatch': 'dispatched' if self._applied_seq else 'none',
            'dispatch_tick': self._applied_seq, 'dispatch_sim_time': self._applied_seq * 0.1,
            'completed_seq': self._applied_seq, 'completion': 'completed' if self._applied_seq else 'none',
            'completion_tick': self._applied_seq, 'completion_sim_time': self._applied_seq * 0.1,
        }
        if self.fast_version == 2:
            meta['fast_policy'].update(scope_id='test', scope_revision=1, ready=True, actions=['Ping'])
        return meta


class RealtimeV2RecordingTest(unittest.TestCase):
    _ping = {0: '<tool_call>{"name":"Ping","arguments":{}}</tool_call>'}

    def worker(self, transport, *, required=False):
        worker = RealtimeWorker(transport.reset, transport.tick, transport.close,
                                synchronous_step=transport.sync_step, timeout=2, record_v2=required)
        self.addCleanup(worker.close)
        return worker

    def test_auto_recording_can_decline_reset_without_affecting_live_actions(self):
        transport = FastReplayTransport(supported=False)
        worker = self.worker(transport)
        worker.reset()
        self.assertFalse(worker.recording_v2_enabled)
        self.assertEqual(worker.replay_v2_checkpoint(), 0)
        _, _, _, info = worker.step(self._ping)
        self.assertTrue(info['realtime']['action_applied'])
        self.assertEqual(len(transport.commands), 1)

        required = self.worker(FastReplayTransport(supported=False), required=True)
        with self.assertRaisesRegex(ValueError, 'fast-policy handshake'):
            required.reset()

    def test_auto_recording_can_decline_unencodable_reset(self):
        transport = FastReplayTransport()
        worker = self.worker(transport)
        with patch('agent_ark.ark_env.realtime_replay_v2._wire_bytes', side_effect=TypeError('not JSON')):
            worker.reset()
        self.assertFalse(worker.recording_v2_enabled)
        self.assertEqual(worker.replay_v2_checkpoint(), 0)
        self.assertTrue(worker.step(self._ping)[3]['realtime']['action_applied'])

    def test_auto_recording_loses_support_on_reset_but_keeps_confirmed_prefix(self):
        for mode in ('realtime', 'sync'):
            with self.subTest(mode=mode):
                transport = FastReplayTransport()
                worker = self.worker(transport)
                try:
                    worker.reset()
                    worker.step(self._ping)
                    checkpoint = worker.replay_v2_checkpoint()
                    prefix = worker.export_replay_v2(checkpoint)
                    transport.supported = False
                    worker.reset(mode=mode)
                    self.assertFalse(worker.recording_v2_enabled)
                    self.assertEqual(worker.replay_v2_checkpoint(), checkpoint)
                    self.assertEqual(worker.export_replay_v2(checkpoint), prefix)
                    if mode == 'realtime':
                        self.assertTrue(worker.step(self._ping)[3]['realtime']['action_applied'])
                    else:
                        self.assertEqual(worker.step(self._ping)[0][0]['action'], self._ping)
                finally:
                    worker.close()

    def test_auto_recording_failures_preserve_a_valid_prefix_and_dispatch_actions(self):
        def bad_post_clock(meta):
            if meta['last_command_seq'] == 2:
                raise ValueError('missing post-dispatch clock')
            return clock(meta)

        faults = (
            patch('agent_ark.ark_env.realtime.clock', side_effect=ValueError('missing dispatch clock')),
            patch('agent_ark.ark_env.realtime.clock', side_effect=bad_post_clock),
            patch('agent_ark.ark_env.realtime_replay_v2._wire_bytes', side_effect=TypeError('not JSON')),
            patch('agent_ark.ark_env.realtime.playback_outcome', side_effect=TypeError('bad outcome')),
        )
        for fault in faults:
            with self.subTest(fault=fault.attribute, side_effect=fault.kwargs.get('side_effect')):
                transport = FastReplayTransport()
                worker = self.worker(transport)
                try:
                    worker.reset()
                    self.assertTrue(worker.recording_v2_enabled)
                    self.assertTrue(worker.step(self._ping)[3]['realtime']['action_applied'])
                    checkpoint = worker.replay_v2_checkpoint()
                    prefix = worker.export_replay_v2(checkpoint)
                    validate_replay_v2(prefix)
                    with fault:
                        self.assertTrue(worker.step(self._ping)[3]['realtime']['action_applied'])
                    self.assertFalse(worker.recording_v2_enabled)
                    self.assertEqual(worker.replay_v2_checkpoint(), checkpoint)
                    self.assertEqual(worker.export_replay_v2(checkpoint), prefix)
                    self.assertTrue(worker.step(self._ping)[3]['realtime']['action_applied'])
                    self.assertEqual(len(transport.commands), 3)
                finally:
                    worker.close()

    def test_unacknowledged_fast_cut_freezes_before_delivery(self):
        transport = FastReplayTransport()
        worker = self.worker(transport)
        worker.reset()
        worker.step(self._ping)
        prefix = worker.export_replay_v2(worker.replay_v2_checkpoint())
        recorder = RealtimeTapeRecorder(2)
        for event in prefix['events']:
            recorder.append(event)

        # The host has marked its new command sent but no Unity exchange has
        # returned yet. A later native reply must not fill this gap retroactively.
        recorder.append({'kind': 'cut', 'sent_actions': {'0': self._ping[0]},
                         'fast_policy': {'sent_to_unity': True}})
        recorder.append({'kind': 'exchange', 'command': {'actions': {'0': self._ping[0]}}})
        self.assertTrue(recorder.stopped)
        self.assertEqual(recorder.checkpoint, len(prefix['events']))
        confirmed = recorder.export_prefix(recorder.checkpoint)
        self.assertEqual(confirmed, prefix)
        validate_replay_v2(confirmed)

    def test_replay_v2_with_legacy_fast_protocol_v1(self):
        from agent_ark.ark_env import fast_policy

        class TriggerRule:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def evaluate(self, sample, *, rgb, timeout_s):
                return 'trigger'

        execute = fast_policy.execute_policy

        def execute_inline(owner, lease, actions, source, *requested):
            return execute(owner, lease, actions, source, *requested, worker_type=TriggerRule)

        transport = FastReplayTransport(fast_version=1)
        worker = self.worker(transport, required=True)
        _, reset_info = worker.reset()
        with patch.object(fast_policy, 'execute_policy', side_effect=execute_inline):
            live, _ = worker.run_fast_policy(self._ping, source='trigger', fields=[], camera_ids=[],
                                             wait_seconds=10, tail_seconds=0, info={})
        self.assertEqual(live[3]['fast_policy']['status'], 'completed')
        tape = worker.export_replay_v2(worker.replay_v2_checkpoint())
        self.assertEqual(tape['fast_policy_version'], 1)
        events = validate_replay_v2(json.loads(json.dumps(tape)))
        self.assertEqual([event['kind'] for event in events], ['reset', 'exchange', 'cut'])
        command = events[1]['command']
        self.assertIn('deadline_tick', command)
        self.assertNotIn('scope_revision', command)
        self.assertNotIn('fast_policy_subscription', command)

        transport = FastReplayTransport(fast_version=1)
        transport.reset_count = 4
        player = RealtimeWorker(transport.reset, transport.tick, transport.close,
                                timeout=2, replay_v2=events)
        self.addCleanup(player.close)
        _, replay_reset = player.reset()
        with patch.object(fast_policy, 'execute_policy', side_effect=AssertionError('no live policy on replay')):
            replay, _, actions, kind = player.replay_v2_delivery()
        self.assertEqual(kind, 'fast')
        self.assertEqual(actions, self._ping)
        self.assertEqual(player.replay_v2_checkpoint(), len(events))
        self.assertEqual(replay[1:3], live[1:3])
        original_epoch = reset_info['realtime']['episode_epoch']
        replay_epoch = replay_reset['realtime']['episode_epoch']
        self.assertNotEqual(replay_epoch, original_epoch)
        self.assertEqual(replay[3]['fast_policy'], {**live[3]['fast_policy'], 'episode_epoch': replay_epoch})
        self.assertEqual(transport.commands[0]['episode_epoch'], replay_epoch)


class RealtimeWorkerTest(unittest.TestCase):
    def messages_text(self, obs):
        from agent_ark.ark_env.ark_env import ArkRolloutContext
        context = ArkRolloutContext()
        context.configure({'env_wrapper_cfg': {'context_manager': {'messages': {
            'enabled': True, 'append_only': True, 'only_return_messages': True,
            'include_images': False,
        }}}})
        rendered = context._attach_messages(deepcopy(obs), is_reset=True)
        self.assertIn('realtime', rendered[0])
        return json.dumps(rendered[0]['messages'])

    def worker(self, transport):
        worker = RealtimeWorker(transport.reset, transport.tick, transport.close,
                                synchronous_step=transport.sync_step, timeout=2)
        self.addCleanup(worker.close)
        return worker

    def test_model_wait_does_not_stop_ticks_or_repeat_source_and_all_io_has_one_owner(self):
        transport = FakeTransport()
        worker = self.worker(transport)
        obs, _ = worker.reset()
        time.sleep(0.05)  # The caller is "performing inference" without step().
        self.assertGreaterEqual(transport.tick_count, 1)
        self.assertEqual(transport.logical_actions, 0)
        result = worker.step({0: 'one action'}, expected_epoch=obs[0]['realtime']['episode_epoch'], observation_seq=0)
        self.assertTrue(result[3]['realtime']['action_applied'])
        self.assertGreater(result[0][0]['realtime']['simulation_time'], 0)
        time.sleep(0.03)
        self.assertEqual(transport.logical_actions, 1)
        self.assertEqual(len(transport.commands), 1)
        worker.close()
        self.assertTrue(transport.closed)
        self.assertEqual(len(set(transport.owner_ids)), 1)
        self.assertNotIn(threading.get_ident(), transport.owner_ids)

    def test_step_waits_for_ack_instead_of_returning_old_snapshot(self):
        transport = FakeTransport(deferred_ack=True)
        worker = self.worker(transport)
        worker.reset()
        result = worker.step({0: 'action'})
        self.assertEqual(result[3]['realtime']['last_applied_command_seq'], 1)
        self.assertTrue(result[3]['realtime']['action_applied'])

    def test_live_watch_is_forward_read_only_and_does_not_advance_the_window_start(self):
        transport = FakeTransport(camera_size=(12, 10), deferred_ack=True)
        worker = self.worker(transport)
        reset_obs, reset_info = worker.reset(frame_history=True)
        self.assertNotIn('_realtime_worker_frame_history', reset_info)
        initial = reset_obs[0]['realtime']
        peek_obs, peek_meta, peek_window = worker.observe(0)
        self.assertEqual([item.sequence for item in peek_window.snapshots], [peek_meta['observation_seq']])
        peek_obs[0]['vis'][0][0].putpixel((0, 0), (255, 255, 255))
        self.assertEqual(peek_window.snapshots[0].images[0][2].getpixel((0, 0))[1], 0)

        _, metadata, watched = worker.observe(0.35, expected_epoch=initial['episode_epoch'])
        self.assertGreaterEqual(watched.snapshots[-1].time_seconds - watched.snapshots[0].time_seconds, 0.35)
        self.assertEqual(watched.snapshots[-1].sequence, metadata['observation_seq'])
        self.assertEqual(metadata['logical_actions'], 0)
        self.assertEqual(transport.commands, [])

        result, stepped = worker.step(
            {0: 'action'}, observation_seq=initial['observation_seq'], include_window=True,
        )
        acknowledged = result[3]['realtime']
        self.assertEqual(acknowledged['based_on_observation_seq'], initial['observation_seq'])
        self.assertTrue(acknowledged['action_applied'])
        self.assertEqual(result[1][0], 0.25 * acknowledged['observation_seq'])
        self.assertEqual(stepped.snapshots[0].sequence, initial['observation_seq'] + 1)
        self.assertEqual(stepped.snapshots[-1].sequence, acknowledged['observation_seq'])
        self.assertLessEqual(metadata['observation_seq'], stepped.snapshots[-1].sequence)

        archives = encode_realtime_window(stepped, {0: 7})
        options = _VideoOptions.validate('frames', [1], 2, None, 2)
        transition = capture_transitions({7: result[0][0]}, archives, attempt=1, step=1, options=options)[7]
        self.assertEqual(transition.kind, 'realtime_window')
        self.assertEqual(set(transition.frames), {1})
        self.assertEqual(len(transition.frames[1]), len(transition.timeline[1]))
        self.assertEqual(transition.timeline[1][-1]['simulation_time_seconds'], acknowledged['simulation_time'])
        for frame, point in zip(transition.frames[1], transition.timeline[1]):
            self.assertEqual(point['simulation_tick'], point['observation_seq'])
            with Image.open(BytesIO(frame)) as image:
                self.assertEqual(image.getpixel((0, 0)), (point['observation_seq'] % 256, 1, 0))

    def test_long_inference_preserves_early_motion_and_terminal_at_native_dual_camera_size(self):
        transport = FakeTransport(terminal_at=145, camera_size=(960, 720))
        worker = self.worker(transport)
        worker.reset(frame_history=True)
        first, _ = worker.step({0: 'start motion'}, include_window=True)
        acknowledged = first[3]['realtime']
        self.assertTrue(transport.terminal_event.wait(4))
        _, metadata, watched = worker.observe(1)
        self.assertTrue(metadata['terminal'])
        self.assertEqual(watched.snapshots[-1].sequence, 145)
        result, window = worker.step({0: 'late action'}, include_window=True)
        sequences = [item.sequence for item in window.snapshots]
        self.assertGreaterEqual(len(sequences), 6)
        self.assertLessEqual(len(sequences), 12)
        self.assertEqual(sequences[0], acknowledged['observation_seq'] + 1)
        self.assertTrue(any(sequences[0] < sequence <= sequences[0] + 8 for sequence in sequences))
        self.assertEqual(sequences[-1], 145)
        self.assertEqual(sequences, sorted(set(sequences)))
        self.assertTrue(window.history_truncated)
        self.assertTrue(result[2]['__all__'])
        self.assertEqual(result[1][0], 0.25 * (144 - acknowledged['observation_seq']) - 1)
        self.assertEqual(transport.logical_actions, 1)
        self.assertLessEqual(worker._history.recent_bytes + worker._history.early_bytes, 64 * 1024 * 1024)
        repeated, repeated_window = worker.step({}, include_window=True)
        self.assertEqual(repeated[1], {})
        self.assertEqual(repeated_window.snapshots, ())

    def test_small_camera_tail_does_not_displace_the_early_samples(self):
        history = _SnapshotHistory()
        history.start_window(0, 0.0)
        for sequence in range(1, 501):
            history.append(_CameraSnapshot(sequence, sequence / 10, sequence, (), 128 * 128 * 4 * 2))
        window = history.window(1, 500)
        sequences = [snapshot.sequence for snapshot in window.snapshots]
        self.assertEqual(sequences[0], 1)
        self.assertEqual(sequences[-1], 500)
        self.assertGreaterEqual(sum(seq <= 80 for seq in sequences), 4)
        self.assertGreaterEqual(sum(seq >= 380 for seq in sequences), 4)
        self.assertEqual(sequences, sorted(set(sequences)))
        self.assertTrue(window.history_truncated)

    def test_png_budget_preserves_noisy_native_dual_camera_endpoints_and_timeline(self):
        pixels = np.random.default_rng(0).integers(0, 256, (2, 720, 960, 3), dtype=np.uint8)
        images = tuple((0, camera, Image.fromarray(pixels[camera])) for camera in range(2))
        snapshots = tuple(
            _CameraSnapshot(sequence, sequence / 10, sequence, images, 960 * 720 * 4 * 2)
            for sequence in range(1, 10)
        )
        archive = encode_realtime_window(_RealtimeWindow(snapshots, False), {0: 7})[7]
        self.assertTrue(archive['history_truncated'])
        self.assertLessEqual(
            sum(len(png) for camera in archive['cameras'].values() for png in camera), 28 * 1024 * 1024,
        )
        for camera, frames in archive['cameras'].items():
            self.assertGreaterEqual(len(frames), 6)
            self.assertLess(len(frames), len(snapshots))
            sequences = [point['observation_seq'] for point in archive['timeline'][camera]]
            self.assertEqual(sequences[0], 1)
            self.assertEqual(sequences[-1], 9)
            self.assertEqual(sequences, sorted(set(sequences)))
            self.assertEqual(len(frames), len(sequences))

    def test_png_image_limit_preserves_the_other_camera(self):
        pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        images = ((0, 0, Image.fromarray(pixels)), (0, 1, Image.new('RGB', (64, 64))))
        snapshot = _CameraSnapshot(1, 0.1, 1, images, 64 * 64 * 4 * 2)
        with patch('agent_ark.ark_env.transition_result._MAX_REALTIME_FRAME_BYTES', 2048):
            archives = encode_realtime_window(_RealtimeWindow((snapshot,), False), {0: 7})
            oversized_view = encode_realtime_window(
                _RealtimeWindow((snapshot,), False), {0: 7}, (0,),
                observed={0: {'vis': [[images[0][2]], [images[1][2]]]}},
            )[7]
        self.assertEqual(set(archives[7]['cameras']), {1})
        self.assertEqual(set(archives[7]['timeline']), {1})
        self.assertTrue(archives[7]['history_truncated'])
        self.assertEqual(oversized_view['cameras'], {})
        self.assertTrue(oversized_view['history_truncated'])

    def test_in_flight_watch_stops_on_reset_close_or_transport_fault(self):
        for interruption in ('reset', 'close', 'fault'):
            with self.subTest(interruption=interruption):
                fail = threading.Event()
                waiting = threading.Event()
                transport = FakeTransport(camera_size=(12, 10))

                def tick(command):
                    if fail.is_set():
                        raise RuntimeError('transport disconnected')
                    return transport.tick(command)

                worker = RealtimeWorker(transport.reset, tick, transport.close, timeout=2)
                try:
                    initial, _ = worker.reset(frame_history=True)
                    old_epoch = initial[0]['realtime']['episode_epoch']
                    wait = worker._snapshots_changed.wait

                    def mark_waiting(timeout):
                        waiting.set()
                        return wait(timeout)

                    with patch.object(worker._snapshots_changed, 'wait', side_effect=mark_waiting):
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            watch = pool.submit(worker.observe, 30, expected_epoch=old_epoch)
                            self.assertTrue(waiting.wait(1))
                            if interruption == 'fault':
                                fail.set()
                                expected = 'owner failed during observation'
                            else:
                                getattr(worker, interruption)()
                                expected = 'interrupted by reset or close'
                            with self.assertRaisesRegex(RuntimeError, expected):
                                watch.result(timeout=1)
                finally:
                    worker.close()

    def test_live_watch_validates_duration_and_epoch_and_requires_opt_in(self):
        worker = self.worker(FakeTransport())
        worker.reset()
        with self.assertRaisesRegex(RuntimeError, 'video_frame_selection=on_demand'):
            worker.observe(0)
        _, info = worker.reset(frame_history=True)
        for value in (-1, None, float('nan'), float('inf'), True, '1', 10**400):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'finite non-negative number'):
                    worker.observe(value)
        with self.assertRaisesRegex(ValueError, 'stale realtime observation'):
            worker.observe(0, expected_epoch='old')
        _, meta, window = worker.observe(0, expected_epoch=info['realtime']['episode_epoch'], capture_frames=False)
        self.assertEqual(meta['episode_epoch'], info['realtime']['episode_epoch'])
        self.assertIsNone(window)

    def test_live_watch_timeout_leaves_the_owner_usable(self):
        transport = FakeTransport(camera_size=(12, 10))

        def frozen_clock(command):
            result = transport.tick(command)
            result[3]['realtime']['simulation_time'] = 0.0
            return result

        worker = RealtimeWorker(transport.reset, frozen_clock, transport.close, timeout=0.15)
        self.addCleanup(worker.close)
        worker.reset(frame_history=True)
        with self.assertRaisesRegex(TimeoutError, 'interval did not elapse'):
            worker.observe(0.1)
        self.assertTrue(worker.step({0: 'action'})[3]['realtime']['action_applied'])

    def test_live_watch_returns_early_with_terminal_snapshot(self):
        transport = FakeTransport(terminal_at=5, camera_size=(12, 10))
        worker = self.worker(transport)
        worker.reset(frame_history=True)
        _, meta, window = worker.observe(30)
        self.assertTrue(meta['terminal'])
        self.assertEqual(meta['simulation_time'], 0.5)
        self.assertEqual(window.snapshots[-1].sequence, 5)
        self.assertEqual(transport.logical_actions, 0)
        self.assertEqual(worker.step({})[1], {0: 0.0})

    def test_terminal_during_inference_latches_rewards_and_rejects_late_action(self):
        transport = FakeTransport(terminal_at=4)
        worker = self.worker(transport)
        worker.reset()
        self.assertTrue(transport.terminal_event.wait(1))
        result = worker.step({0: 'late action'})
        self.assertTrue(result[2]['__all__'])
        self.assertEqual(result[0][0]['realtime']['simulation_tick'], 4)
        self.assertEqual(result[3]['realtime']['action_rejected'], 'terminal')
        self.assertFalse(result[3]['realtime']['action_applied'])
        self.assertIn('not executed because the episode terminated', self.messages_text(result[0]))
        self.assertEqual(transport.commands, [])
        self.assertEqual(result[1][0], -0.25)  # Three shaping rewards and terminal.
        self.assertEqual(worker.step({0: 'still late'})[1], {})
        self.assertEqual(transport.reset_count, 1)

    def test_busy_and_invalid_commands_explain_nonexecution_in_message_only_feedback(self):
        statuses = {
            'rejected_busy': 'another logical action is still running',
            'rejected_empty_source': 'the submission contained no executable action',
        }
        for status, reason in statuses.items():
            with self.subTest(status=status):
                transport = FakeTransport()
                def rejected_tick(command):
                    transport._owner()
                    time.sleep(0.005)
                    transport.tick_count += 1
                    if command is not None:
                        transport._last_seq = command['command_seq']
                    result = transport.result()
                    result[3]['realtime']['command_status'] = status
                    return result
                worker = RealtimeWorker(transport.reset, rejected_tick, transport.close, timeout=2)
                try:
                    worker.reset()
                    result = worker.step({0: 'command'})
                    self.assertFalse(result[3]['realtime']['action_applied'])
                    self.assertIn('not executed because ' + reason, self.messages_text(result[0]))
                finally:
                    worker.close()

    def test_old_epoch_after_explicit_reset_is_rejected_before_command_is_sent(self):
        transport = FakeTransport()
        worker = self.worker(transport)
        initial, _ = worker.reset()
        current, _ = worker.reset()
        with self.assertRaisesRegex(ValueError, 'stale realtime action'):
            worker.step({0: 'old'}, expected_epoch=initial[0]['realtime']['episode_epoch'])
        self.assertEqual(transport.commands, [])
        result = worker.step({0: 'current'}, expected_epoch=current[0]['realtime']['episode_epoch'])
        self.assertTrue(result[3]['realtime']['action_applied'])
        self.assertEqual(transport.commands[0]['command_seq'], 1)

    def test_sync_realtime_sync_reset_switches_background_driving_explicitly(self):
        transport = FakeTransport()
        worker = self.worker(transport)
        obs, info = worker.reset(mode='sync')
        self.assertNotIn('_realtime_worker_sync', info)
        time.sleep(0.02)
        self.assertEqual(transport.tick_count, 0)
        worker.step({0: 'sync'})
        self.assertEqual(transport.tick_count, 1)
        worker.reset(mode='realtime')
        time.sleep(0.03)
        self.assertGreater(transport.tick_count, 0)
        worker.reset(mode='sync')
        time.sleep(0.02)
        self.assertEqual(transport.tick_count, 0)

    def test_timeout_poisoning_does_not_transfer_close_to_caller_thread(self):
        transport = FakeTransport()
        gate = threading.Event()
        entered = threading.Event()
        def slow_reset(**kwargs):
            entered.set()
            gate.wait(1)
            return transport.reset(**kwargs)
        worker = RealtimeWorker(slow_reset, transport.tick, transport.close, timeout=0.03)
        try:
            with self.assertRaisesRegex(RuntimeError, 'operation timed out'):
                worker.reset()
            self.assertTrue(entered.is_set())
            with self.assertRaisesRegex(RuntimeError, 'only close is allowed'):
                worker.step({0: 'must not enqueue'})
            gate.set()
            worker.close()
            self.assertTrue(transport.closed)
            self.assertEqual(len(set(transport.owner_ids)), 1)
            self.assertNotIn(threading.get_ident(), transport.owner_ids)
        finally:
            gate.set()
            if not worker._closed:
                worker.close()

    def test_failed_worker_cleanup_cannot_report_closed_until_owner_has_exited(self):
        transport = FakeTransport()
        close_entered = threading.Event()
        release_close = threading.Event()
        def broken_tick(command):
            raise RuntimeError('transport disconnected')
        def slow_close():
            close_entered.set()
            release_close.wait(1)
            transport.close()
        worker = RealtimeWorker(transport.reset, broken_tick, slow_close, timeout=0.05)
        try:
            worker.reset()
            self.assertTrue(close_entered.wait(1))
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, 'cleanup is still running'):
                    worker.close()
                self.assertFalse(worker._closed)
                self.assertTrue(worker._thread.is_alive())
            release_close.set()
            worker._thread.join(1)
            worker.close()
            self.assertTrue(worker._closed)
            self.assertFalse(worker._thread.is_alive())
        finally:
            release_close.set()
            worker._thread.join(1)


class RealtimeConfigTest(unittest.TestCase):
    def test_realtime_on_demand_preserves_stock_transport_and_requires_zero_capture_interval(self):
        config = realtime_config(capture_interval=0, env_wrapper_cfg={'video_frame_selection': 'on_demand'})
        payload = EnvWrapper._build_unity_env_params_payload(config)
        self.assertEqual(payload['capture_interval'], 0)
        self.assertTrue(EnvWrapper._on_demand_video_enabled(config))
        self.assertFalse(EnvWrapper._sync_on_demand_video_enabled(config))
        for invalid in (None, True, False, 0.0, '0', -1, 1):
            with self.subTest(interval=invalid):
                with self.assertRaisesRegex(ValueError, 'requires integer capture_interval=0'):
                    EnvWrapper._build_unity_env_params_payload(dict(config, capture_interval=invalid))

    def test_local_func_render_error_terminal_keeps_effective_clock_and_messages_consistent(self):
        from agent_ark.ark_env.ark_sub_env import ArkSubEnv
        from agent_ark.ark_env.ark_env import ArkRolloutContext
        sub = object.__new__(ArkSubEnv)
        config = realtime_config()
        config.update({'action_mode': 'func', 'done_on_script_error': True})
        sub.env_info_mgr = SimpleNamespace(env_config=config)
        sub.cfg = {}
        sub.ml_unity_id_map = {10: 0}
        sub.agent_done_dict = {10: False}
        sub.env_num = 1
        sub.behavior_name = 'behavior'
        sub.env_spec = SimpleNamespace(action_spec=SimpleNamespace(empty_action=lambda count: None))
        sub._tool_manifest_by_unity_id = {0: {'tools': [{
            'name': 'Ping', 'kind': 'method', 'access': 'call', 'arguments': [],
        }]}}
        sub._code_wrapper_by_unity_id = {}
        channel = AgentRawBytesChannel(0, enable_realtime=True)
        raw_snapshot = {
            'protocol_version': 1, 'episode_epoch': 'episode', 'observation_seq': 2,
            'simulation_time': 0.2, 'simulation_tick': 10, 'logical_actions': 0,
            'last_command_seq': 1, 'last_applied_command_seq': 0,
            'command_status': 'rejected_empty_source', 'terminal': False,
            'terminal_reward': 0.0, 'truncated': False,
        }
        channel.realtime_snapshot = deepcopy(raw_snapshot)
        sub.code_act_channels = [channel]
        sub.image_channels = []
        decisions = SimpleNamespace(agent_id=np.array([10]), agent_id_to_index={10: 0}, reward=np.array([0.0]))
        terminals = SimpleNamespace(agent_id=np.array([], dtype=int), agent_id_to_index={})
        sub.env = SimpleNamespace(
            set_actions=lambda *args: None, step=lambda: None,
            get_steps=lambda name: (decisions, terminals),
        )
        sub._get_agent_visual_observations = lambda batch, ml_id: []
        sub._attach_image_payloads_to_obs = lambda obs, payloads: None
        sub.post_process_obs = lambda obs: obs
        command = {
            'protocol_version': 1, 'episode_epoch': 'episode',
            'command_seq': 1, 'observation_seq': 1,
            'actions': {10: '<tool_call>not-json</tool_call>'},
        }
        obs, reward, done, info = sub._realtime_transport_step(command)
        self.assertTrue(done['__all__'])
        self.assertEqual(reward[10], -1.0)
        self.assertIn(10, info['func_render_errors'])
        self.assertTrue(obs[10]['skip_infer'])
        self.assertTrue(obs[10]['realtime']['terminal'])
        self.assertEqual(obs[10]['realtime']['terminal_reward'], -1.0)
        self.assertEqual(obs[10]['realtime']['terminal_origin'], 'wrapper_script_error')
        self.assertFalse(obs[10]['realtime']['unity_terminal'])
        self.assertEqual(info['realtime'], obs[10]['realtime'])
        self.assertEqual(channel.realtime_snapshot, raw_snapshot)
        for append_only in (False, True):
            with self.subTest(append_only=append_only):
                context = ArkRolloutContext()
                context.configure({'env_wrapper_cfg': {'context_manager': {'messages': {
                    'enabled': True, 'append_only': append_only, 'only_return_messages': True,
                    'include_images': False,
                }}}})
                rendered = context._attach_messages(deepcopy(obs), is_reset=True)
                self.assertTrue(rendered[10]['skip_infer'])
                self.assertEqual(rendered[10]['realtime']['terminal_origin'], 'wrapper_script_error')
                text = json.dumps(rendered[10]['messages'])
                self.assertIn('frozen until reset', text)
                self.assertNotIn('continues running during inference', text)

    def test_terminal_clock_feedback_matches_latched_frozen_state_in_messages(self):
        from agent_ark.ark_env.ark_sub_env import ArkSubEnv
        from agent_ark.ark_env.ark_env import ArkRolloutContext
        sub = object.__new__(ArkSubEnv)
        sub.ml_unity_id_map = {0: 0}
        channel = AgentRawBytesChannel(0, enable_realtime=True)
        sub.code_act_channels = [channel]
        for terminal in (False, True):
            with self.subTest(terminal=terminal):
                channel.realtime_snapshot = {
                    'protocol_version': 1, 'episode_epoch': 'episode',
                    'observation_seq': 3, 'simulation_time': 2.0,
                    'command_status': 'applied', 'terminal': terminal,
                }
                obs = {0: {'step_msg': '', 'skip_infer': False}}
                sub._attach_realtime_metadata(obs, {})
                context = ArkRolloutContext()
                context.configure({'env_wrapper_cfg': {'context_manager': {'messages': {
                    'enabled': True, 'append_only': True, 'only_return_messages': True,
                    'include_images': False,
                }}}})
                rendered = context._attach_messages(obs, is_reset=True)
                text = json.dumps(rendered[0]['messages'])
                if terminal:
                    self.assertIn('frozen until reset', text)
                    self.assertNotIn('continues running during inference', text)
                else:
                    self.assertIn('continues running during inference', text)

    def test_sync_has_no_new_requirements_or_mutations(self):
        config = {'realtime': {'max_episode_sim_seconds': 'irrelevant'}}
        original = deepcopy(config)
        self.assertEqual(execution_mode(config), 'sync')
        self.assertIsNone(validate_realtime_config(config))
        self.assertEqual(config, original)

    def test_task_overlay_does_not_require_or_rewrite_baseline_placeholders(self):
        baseline = {'width': 300, 'task_params': {'stale': True}}
        expected = deepcopy(baseline)
        task = realtime_config()
        merged = EnvInfoManager._overlay_env_with_task_config(baseline, task)
        self.assertEqual(merged['execution_mode'], 'realtime')
        self.assertEqual(merged['realtime'], task['realtime'])
        self.assertEqual(baseline, expected)
        self.assertNotIn('task_params', merged)

    def test_omitted_transport_default_is_materialized_for_unity_without_mutating_authoring(self):
        config = realtime_config(realtime={'max_episode_sim_seconds': '30'})
        original = deepcopy(config)
        effective = materialize_realtime_config(config)
        self.assertEqual(effective['realtime']['transport_interval_seconds'], 0.1)
        self.assertEqual(effective['realtime']['max_episode_sim_seconds'], 30.0)
        self.assertEqual(config, original)
        from agent_ark.ark_env.direct_env import EnvWrapper
        payload = EnvWrapper._build_unity_env_params_payload(config)
        self.assertEqual(payload['realtime'], effective['realtime'])

    def test_invalid_modes_and_unsupported_contracts_fail(self):
        cases = [
            {'execution_mode': 'Realtime'}, {'execution_mode': None},
            realtime_config(num_parallel_envs=2), realtime_config(obs_mode='video'),
            realtime_config(engine_para={'time_scale': 4}),
            realtime_config(engine_para={'time_scale': 1, 'capture_frame_rate': 50}),
            realtime_config(env_wrapper_cfg={'initial_observation': {'enabled': True}}),
            realtime_config(realtime={}),
            realtime_config(realtime={'max_episode_sim_seconds': True}),
            realtime_config(realtime={'max_episode_sim_seconds': float('inf')}),
            realtime_config(realtime={'max_episode_sim_seconds': 5, 'transport_interval_seconds': 0}),
        ]
        for config in cases:
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_realtime_config(config)
        self.assertEqual(validate_realtime_config(realtime_config())['transport_interval_seconds'], 0.1)

    def test_channel_metadata_does_not_pollute_task_prompt_or_logs(self):
        channel = AgentRawBytesChannel(0, enable_realtime=True)
        class Message:
            def get_raw_bytes(self):
                return b'[realtime]{"protocol_version":1,"episode_epoch":"e"}'
        channel.on_message_received(Message())
        self.assertEqual(channel.get_step_msgs(), [])
        self.assertEqual(channel.realtime_snapshot['episode_epoch'], 'e')
        command = {'protocol_version': 1, 'episode_epoch': 'e', 'command_seq': 2, 'observation_seq': 1}
        channel.send_realtime_action(command, 'source')
        self.assertTrue(channel.message_queue[0].startswith(b'[realtime_act]'))

    def test_legacy_channel_still_treats_realtime_prefix_as_arbitrary_log_text(self):
        channel = AgentRawBytesChannel(0)
        class Message:
            def get_raw_bytes(self):
                return b'[realtime]legacy task log, not JSON'
        channel.on_message_received(Message())
        self.assertEqual(channel.get_step_msgs(), ['[realtime]legacy task log, not JSON'])
        self.assertIsNone(channel.realtime_snapshot)

    def test_message_only_observations_keep_epoch_for_all_context_modes(self):
        from agent_ark.ark_env.ark_env import ArkRolloutContext
        for append_only in (True, False):
            for return_mode in ('delta', 'full'):
                with self.subTest(append_only=append_only, return_mode=return_mode):
                    context = ArkRolloutContext()
                    context.configure({'env_wrapper_cfg': {'context_manager': {'messages': {
                        'enabled': True, 'append_only': append_only,
                        'return_mode': return_mode, 'only_return_messages': True,
                        'include_images': False,
                    }}}})
                    original = {0: {'step_msg': '<task_prompt>task</task_prompt>', 'realtime': {'episode_epoch': 'first'}}}
                    initial = context._attach_messages(deepcopy(original), is_reset=True)
                    self.assertEqual(initial[0]['realtime']['episode_epoch'], 'first')
                    following = context._attach_messages(deepcopy(original), is_reset=False)
                    self.assertEqual(following[0]['realtime']['episode_epoch'], 'first')

    def test_realtime_to_sync_reset_drains_old_protocol_before_disabling_parser(self):
        from agent_ark.ark_env.ark_sub_env import ArkSubEnv
        channel = AgentRawBytesChannel(0, enable_realtime=True)
        sub = object.__new__(ArkSubEnv)
        sub.env_info_mgr = SimpleNamespace(env_config={'execution_mode': 'sync'}, task_prompt={})
        sub.code_act_channels = [channel]
        sub.env_num = 1
        sub.behavior_name = 'behavior'
        sub.env_spec = SimpleNamespace(action_spec=SimpleNamespace(empty_action=lambda n: None))
        sub.raw_byte_channel = SimpleNamespace(send_raw_data=lambda data: None)
        batch = SimpleNamespace(agent_id_to_index={0: 0})
        sub._await_reset_step_batch = lambda: (batch, None)
        sub._filter_task_prompt_language = lambda text: text
        sub._prepare_unity_for_reset = lambda: None
        sub._refresh_code_wrappers_from_task_prompt = lambda: None
        sub._send_env_params_via_raw_bytes = lambda: None
        sub._validate_formal_reset_status = lambda prompts: None
        sub._build_reset_obs_payload = lambda prompt: {'step_msg': prompt}
        sub._get_agent_id_map = lambda decisions: {0: 0}
        sub._get_agent_visual_observations = lambda decisions, ml_id: []
        sub._apply_initial_observation_warmup = lambda obs, info, prompt: (obs, info)
        sub.post_process_obs = lambda obs: obs
        class Message:
            def __init__(self, payload): self.payload = payload
            def get_raw_bytes(self): return self.payload
        def emit_old():
            channel.on_message_received(Message(b'<task_prompt>old rt</task_prompt>'))
            channel.on_message_received(Message(b'[realtime]{"protocol_version":1,"episode_epoch":"old","observation_seq":2}'))
        def soft_reset():
            self.assertTrue(channel.enable_realtime)
            emit_old()
            sub._get_task_prompt_after_reset()
            return {}, {}
        sub.soft_reset = soft_reset
        steps = []
        def step():
            steps.append(channel.enable_realtime)
            if len(steps) == 1:
                channel.on_message_received(Message(b'[realtime]{"protocol_version":1,"episode_epoch":"old","observation_seq":3}'))
        def reset():
            self.assertFalse(channel.enable_realtime)
            channel.on_message_received(Message(b'<task_prompt>new sync</task_prompt>'))
        sub.env = SimpleNamespace(set_actions=lambda *args: None, step=step, reset=reset,
                                  get_steps=lambda name: (batch, None))
        obs, _ = sub._reset_prepared()
        self.assertEqual(steps, [True, False])
        self.assertIn('new sync', obs[0]['step_msg'])
        self.assertFalse(channel.enable_realtime)
        self.assertIsNone(channel.realtime_snapshot)


if __name__ == '__main__':
    unittest.main()
