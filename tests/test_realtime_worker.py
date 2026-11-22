import sys
import json
import numpy as np
import threading
import time
import unittest
from types import SimpleNamespace
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from agent_ark.ark_env.realtime import RealtimeWorker, execution_mode, validate_realtime_config, materialize_realtime_config
from agent_ark.ark_env.direct_env import EnvInfoManager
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
    def __init__(self, *, terminal_at=None, deferred_ack=False):
        self.owner_ids = []
        self.reset_count = 0
        self.tick_count = 0
        self.logical_actions = 0
        self.commands = []
        self.terminal_at = terminal_at
        self.deferred_ack = deferred_ack
        self.pending = None
        self.closed = False
        self.mode = 'realtime'
        self._last_seq = 0
        self._applied_seq = 0
        self.terminal_event = threading.Event()

    def _owner(self):
        self.owner_ids.append(threading.get_ident())

    def reset(self, *, mode='realtime', **kwargs):
        self._owner()
        self.mode = mode
        self.reset_count += 1
        self.tick_count = 0
        self.logical_actions = 0
        self._last_seq = self._applied_seq = 0
        self.pending = None
        if mode == 'sync':
            return {0: {}}, {'_realtime_worker_sync': True}
        return self.result()[0], {'realtime': self.metadata()}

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
        return ({0: {'realtime': meta, 'step_msg': [f'tick-{self.tick_count}']}},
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
