"""Opt-in local Python vision policies, using the scoped realtime transport."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
import threading
import time
from types import SimpleNamespace

from PIL import Image
import pytest

from agent_ark.ark_env.fast_policy import FastPolicyInterrupted
from agent_ark.ark_env.fast_policy_rules import FastPolicyError, FastPolicyRgbFrame
from agent_ark.ark_env.realtime import RealtimeWorker
from agent_ark.ark_env.realtime_replay_v2 import validate_replay_v2
from agent_ark.ark_env.vision_program import VisionPublicationError, VisionWorkspace
from test_ark_env_rollout_semantics import make_env
from test_fast_policy_bridge import FakePlayer, make_ark_env

_CLOCK = dict(seq=3, skipped=1, time_s=.125)
_PIXEL = FastPolicyRgbFrame(1, 1, b'\x01\x02\x03')
_PING = '<tool_call>{"name":"Ping","arguments":{}}</tool_call>'
_INFO = {'fast_policy_scope_revision': 1}
_DYNAMIC = """def on_sample(rgb, sample, state):
    assert set(sample) == {'seq', 'time_s', 'skipped'}
    assert rgb.shape == (2, 2, 3) and int(rgb[0, 0, 0]) in (20, 200)
    if not state:
        state.update(sample)
        return {'name': 'Ping', 'arguments': {}}
    assert sample['seq'] > state['seq'] and sample['time_s'] > state['time_s']
    assert sample['skipped'] == sample['seq'] - state['seq'] - 1
    return {'name': 'Tap', 'arguments': {'x': 3}}
"""


def write(work, source):
    (work.root / 'policy.py').write_text(source, encoding='utf-8')
    return work.publish('policy.py')


def evaluate(worker):
    return worker.evaluate(_CLOCK, rgb=_PIXEL, timeout_s=.5)


def test_snapshot_identity_metadata_environment_and_lifetime(tmp_path, monkeypatch):
    monkeypatch.setenv('AGENTARK_ENV_PATH', 'host-player')
    monkeypatch.setenv('OPENAI_API_KEY', 'dummy-value')
    with VisionWorkspace(tmp_path) as work:
        (tmp_path / 'weights.txt').write_text('3')
        (tmp_path / 'policy.py').write_text("""import os, sys
assert 'OPENAI_API_KEY' not in os.environ and 'AGENTARK_ENV_PATH' not in os.environ
assert sys.flags.isolated and sys.flags.no_site
assert os.path.abspath('.') == os.environ['HOME']
from pathlib import Path
import numpy as np
def on_sample(rgb, sample, state):
    print('diagnostic output is discarded')
    assert rgb.shape == (1, 1, 3) and rgb.dtype == np.uint8
    assert sample == dict(seq=3, skipped=1, time_s=.125)
    assert rgb[0, 0, 2] == int(Path('weights.txt').read_text())
    if not state:
        state['seen'] = True
        return 'wait'
    return 'finish'
""")
        first = work.publish('policy.py', ['weights.txt'])
        assert first is work.publish('policy.py', ['weights.txt'])
        (tmp_path / 'weights.txt').write_text('4')
        assert first.policy_id != work.publish('policy.py', ['weights.txt']).policy_id
        (tmp_path / 'policy.py').write_text('raise RuntimeError()')
        audit = first.audit()
        assert audit['entrypoint'] == 'policy.py'
        assert audit['files'][0]['sha256'] == hashlib.sha256(audit['source'].encode('utf-8')).hexdigest()
        assert audit['files'][1] == dict(path='weights.txt', bytes=1, sha256=hashlib.sha256(b'3').hexdigest())
        with work.worker(work.resolve(first.policy_id)) as worker:
            assert evaluate(worker) == 'wait'
            assert evaluate(worker) == 'finish'
            process = worker._process
        assert process.wait(timeout=1) is not None
        with VisionWorkspace(tmp_path) as other:
            with pytest.raises(ValueError):
                other.resolve(first.policy_id)
            with pytest.raises(ValueError):
                with other.worker(first):
                    pytest.fail('Other seats cannot use the publication')
    assert (tmp_path / 'policy.py').is_file()
    with pytest.raises(ValueError):
        work.resolve(first.policy_id)


def test_publication_confines_input_and_rejects_linked_assets(tmp_path):
    root = tmp_path / 'work'
    root.mkdir()
    original = tmp_path / 'other.py'
    original.write_text('def on_sample(*args): return "wait"')
    os.link(original, root / 'link.py')
    with VisionWorkspace(root) as work:
        for path in ('../other.py', str(original), 'link.py', 'a/../b.py', './b.py',
                     'sub//file.py', 'b.py:zone.py', 'sub\\file.py', 'nul.py', '', 'no_file.py'):
            with pytest.raises(ValueError):
                work.publish(path)
        write(work, 'def on_sample(*args): return "finish"')
        with pytest.raises(ValueError):
            work.publish('policy.py', ['link.py'])
        with pytest.raises(ValueError):
            work.publish('policy.py', ['policy.py'])
        with pytest.raises(ValueError):
            write(work, 'x' * 262145)
        with pytest.raises(ValueError):
            VisionWorkspace(root, backend='unknown')


def test_publication_limit_retains_previous_policy_ids(tmp_path):
    with VisionWorkspace(tmp_path) as work:
        published = [write(work, f'# revision {revision}\ndef on_sample(*args): return "wait"')
                     for revision in range(128)]
        assert len({program.policy_id for program in published}) == 128
        assert work.resolve(published[0].policy_id) is published[0]
        assert write(work, '# revision 0\ndef on_sample(*args): return "wait"') is published[0]
        with pytest.raises(VisionPublicationError, match='128 of 128 unique programs'):
            write(work, '# revision 128\ndef on_sample(*args): return "wait"')
        assert work.resolve(published[-1].policy_id) is published[-1]


def test_publication_custom_limit_and_repeated_asset_byte_quota(tmp_path, monkeypatch):
    monkeypatch.setattr('agent_ark.ark_env.vision_program._MAX_PROGRAM_BYTES', 80)
    weights = tmp_path / 'weights.bin'
    weights.write_bytes(b'W' * 40)
    (tmp_path / 'same.bin').write_bytes(weights.read_bytes())
    script = tmp_path / 'policy.py'
    def publish(work, source, *assets):
        script.write_text(source, encoding='utf-8')
        return work.publish('policy.py', list(assets))

    with VisionWorkspace(tmp_path, max_unique_publications=5) as work:
        original = publish(work, 'x=1', 'weights.bin')
        with pytest.raises(VisionPublicationError, match=r'43 bytes retained, 43 additional bytes'):
            publish(work, 'x=2', 'weights.bin')
        assert work.resolve(original.policy_id).audit() == original.audit()
        assert work._program_bytes == 43

    with VisionWorkspace(tmp_path, max_unique_publications=3, deduplicate_program_bytes=True) as work:
        first = publish(work, 'x=1', 'weights.bin')
        assert first.policy_id == original.policy_id
        assert first.audit() == original.audit()
        second = publish(work, 'x=2', 'weights.bin')
        # Equal bytes are shared; the filename is still part of the immutable identity.
        third = publish(work, 'x=2', 'same.bin')
        assert len({first.policy_id, second.policy_id, third.policy_id}) == 3
        assert first._files[1][1] is second._files[1][1] is third._files[1][1]
        assert second.audit()['files'][1]['path'] == 'weights.bin'
        assert third.audit()['files'][1]['path'] == 'same.bin'
        assert work._program_bytes == 46
        with pytest.raises(VisionPublicationError, match='3 of 3 unique programs'):
            publish(work, 'x=3', 'weights.bin')
        assert publish(work, 'x=1', 'weights.bin') is first

    with VisionWorkspace(tmp_path, max_unique_publications=5, deduplicate_program_bytes=True) as work:
        first = publish(work, 'x=1', 'weights.bin')
        weights.write_bytes(b'Z' * 40)
        with pytest.raises(VisionPublicationError, match=r'43 bytes retained, 43 additional bytes'):
            publish(work, 'x=2', 'weights.bin')
        assert work._program_bytes == 43
        assert work.resolve(first.policy_id)._files[1][1] == b'W' * 40
        # The single-publication limit is still applied, before content deduplication.
        weights.write_bytes(b'W' * 40)
        with pytest.raises(ValueError, match='publication quota'):
            publish(work, 'x=2', 'weights.bin', 'same.bin')
        assert work._program_bytes == 43


@pytest.mark.parametrize('limit', [0, -1, True, 'auto', '128', 1.5])
def test_workspace_requires_resolved_positive_publication_limit(tmp_path, limit):
    with pytest.raises(ValueError, match='positive max_unique_publications'):
        VisionWorkspace(tmp_path, max_unique_publications=limit)


@pytest.mark.parametrize('body,code', [
    ('while True: pass', 'worker_timeout'),
    ('raise RuntimeError("do not echo")', 'worker_error'),
    ('return "x" * 10000', 'worker_error'),
    ('return "bad response"', 'worker_error'),
])
def test_worker_bounded_diagnostics_termination(tmp_path, body, code):
    with VisionWorkspace(tmp_path) as work:
        program = write(work, 'def on_sample(*args):\n    ' + body)
        with work.worker(program) as worker:
            with pytest.raises(FastPolicyError) as error:
                worker.evaluate(_CLOCK, rgb=_PIXEL, timeout_s=.20)
            assert error.value.code == code
            assert 'do not echo' not in str(error.value)
        assert worker._process.wait(timeout=1) is not None


def test_workspace_close_interrupts_module_initialization(tmp_path):
    ready = threading.Event()
    with VisionWorkspace(tmp_path) as work, ThreadPoolExecutor(max_workers=1) as pool:
        program = write(work, 'import time\ntime.sleep(30)')
        def run():
            with work.worker(program, on_started=lambda _: ready.set()):
                pytest.fail('An interrupted worker must not accept samples')
        future = pool.submit(run)
        assert ready.wait(timeout=2)
        work.close()
        with pytest.raises(FastPolicyError):
            future.result(timeout=1)
        assert not work._workers


@pytest.mark.skipif(os.name != 'nt', reason='Verifies the native Windows Job Object')
def test_closing_worker_stops_its_child_process(tmp_path):
    import ctypes
    from ctypes.wintypes import HANDLE
    kernel = ctypes.WinDLL('kernel32')
    kernel.OpenProcess.restype = HANDLE
    with VisionWorkspace(tmp_path) as work:
        program = write(work, """import sys,subprocess
def on_sample(*args):
    child = subprocess.Popen([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(10)'])
    return {'name': 'Example', 'arguments': {'pid': child.pid}}
""")
        with work.worker(program) as worker:
            child_pid = evaluate(worker)['arguments']['pid']
            child = HANDLE(kernel.OpenProcess(0x00100000, False, child_pid))
            assert child and kernel.WaitForSingleObject(child, 0) == 258
        try:
            assert kernel.WaitForSingleObject(child, 1000) == 0
        finally:
            kernel.CloseHandle(child)


class ScopedCamera(FakePlayer):
    def __init__(self):
        super().__init__()
        self.camera_enabled = self.camera_allowed = True
        self.subscription = None
        self.subscriptions = []
        self.revision = 1
        self.scope = {}
        self.contract_change = {}
        self.rescope = self.end_on_complete = False

    def reset(self, **kwargs):
        self.subscription = None
        obs, info = super().reset(**kwargs)
        info.update(_realtime_worker_fast_version=2, _realtime_worker_vision_only=True)
        return obs, info

    def tick(self, command):
        if command and 'fast_policy_subscription' in command:
            request = command['fast_policy_subscription']
            self.subscription = request if request['active'] else None
            self.subscriptions.append(request)
            command = command if 'command_seq' in command else None
        prior = self.completed
        obs, rewards, done, info = super().tick(command)
        if self.completed != prior:
            rewards[1] = float(self.completed[0]) / 10
            if self.rescope:
                self.revision += 1
            if self.end_on_complete:
                info['realtime'].update(terminal=True, terminal_reward=-1.)
                obs[1]['realtime'] = deepcopy(info['realtime'])
                done[1] = done['__all__'] = True
        return obs, rewards, done, info

    def _result(self, index, reward):
        obs, rewards, done, info = super()._result(index, reward)
        if self.accepted is None:
            info['realtime']['last_applied_command_tick'] = 0
        extension = info['realtime']['fast_policy']
        sub = self.subscription or {}
        extension.update(version=2, scope_id='camera', scope_revision=self.revision,
                         ready=True, actions=['Ping', 'Tap'], fields={}, values={},
                         sample_valid=bool(sub), camera_id=sub.get('camera_id'),
                         subscription_id=sub.get('subscription_id'))
        extension.update(self.scope)
        if sub:
            extension.update(self.contract_change)
        obs[1]['realtime'] = deepcopy(info['realtime'])
        return obs, rewards, done, info


@pytest.fixture
def rig(tmp_path):
    player = ScopedCamera()
    owner = RealtimeWorker(player.reset, player.tick, player.close, timeout=3)
    try:
        env, transitions = make_ark_env(owner, max_attempts=2)
        env.sub_env._tool_manifest_by_unity_id[1]['tools'].extend([
            {'name': 'Tap', 'arguments': [dict(name='x', type='int', required=True, minimum=0, maximum=4)]},
            {'name': 'Other', 'arguments': []},
        ])
        env.max_steps_per_attempt = 64
        with VisionWorkspace(tmp_path) as work:
            player.clock.set()
            yield SimpleNamespace(env=env, transitions=transitions, work=work, player=player, owner=owner)
    finally:
        owner.close()


def control(rig, program, *, max_actions=2, revision=1):
    return rig.env.run_controller(program=program, camera_id=0, max_actions=max_actions,
                                  max_sim_ms=18000, info=dict(fast_policy_scope_revision=revision))


@pytest.mark.parametrize('scope,camera_id,status', [
    (dict(scope_id=None, ready=False, camera_ids=[], actions=[]), 0, 'rejected_scope'),
    (dict(ready=False), 0, 'rejected_not_ready'),
    ({}, 1, 'rejected_subscription'),
])
def test_controller_preflight_rejection_records_replayable_cut(rig, scope, camera_id, status):
    rig.player.scope = scope
    rig.owner.configure_recording_v2(True)
    rig.env.sub_env.reset()
    (rig.work.root / 'policy.py').write_text(_DYNAMIC, encoding='utf-8')
    _, _, _, published = rig.env.publish_policy(workspace=rig.work, entrypoint='policy.py', info=_INFO)
    program = rig.work.resolve(published['publish_policy']['policy_id'])
    _, _, _, output = rig.env.run_controller(
        program=program, camera_id=camera_id, max_actions=32, max_sim_ms=30000, info=_INFO)
    controller = output['controller']
    assert controller['status'] == status
    assert controller['sent'] == controller['logical_actions_delta'] == rig.env._attempt_step == 0
    assert not rig.player.commands and not rig.player.subscriptions
    tape = rig.owner.export_replay_v2(rig.owner.replay_v2_checkpoint())
    reset, publish, cut = validate_replay_v2(tape)
    assert 'started_sim_time' not in publish['fast_policy']
    assert cut['sent_actions'] == {} and cut['fast_policy']['status'] == status
    start = reset['state']['realtime']['simulation_time']
    assert cut['fast_policy']['started_sim_time'] == controller['started_sim_time'] == start
    assert controller['steps'][0]['started_sim_time'] == start
    assert cut['fast_policy']['ended_sim_time'] == controller['ended_sim_time']


@pytest.mark.parametrize('delta', [True, False])
def test_controller_commits_each_action_and_delivers_turn_rewards(rig, delta):
    env, player = rig.env, rig.player
    env.rollout_ctx.msg_ctx = SimpleNamespace(append_only=True, return_mode='delta' if delta else 'full')
    def messages(obs, rollout_done):
        obs[1]['messages'] = [len(rig.transitions)]
        return obs
    env.rollout_ctx.finalize_obs = messages
    obs, reward, done, output = control(rig, write(rig.work, _DYNAMIC))
    result = output['controller']
    assert reward[1] == pytest.approx(.3) and not done['__all__']
    assert obs[1]['messages'] == ([1, 2] if delta else [2])
    assert result['status'] == 'completed' and result['sent'] == result['logical_actions_delta'] == 2
    assert len(player.commands) == env._attempt_step == len(rig.transitions) == 2
    assert sum(sub['active'] for sub in player.subscriptions) == 1
    assert [item['reward'][1] for item in result['steps']] == [.1, .2]
    assert [item['command_seq'] for item in result['steps']] == [1, 2]
    assert result['steps'][0]['completion_sim_time'] < result['steps'][1]['trigger_sim_time']
    assert player.commands[0]['actions'][1] == _PING
    assert '"name":"Tap"' in player.commands[1]['actions'][1]
    assert [step['code_act'][1]['action'] for step in rig.transitions] == [
        command['actions'][1] for command in player.commands]
    assert not rig.work._workers


@pytest.mark.parametrize('terminal', [False, True])
def test_replay_controller_settles_each_cut_once_and_preserves_attempt_boundary(terminal):
    env = make_env([], max_attempts=2)
    env._attempt_step = 0
    env.sub_env._take_transition_frames = lambda: {}
    env.rollout_ctx.msg_ctx = SimpleNamespace(append_only=True, return_mode='delta')
    transitions = []
    env.rollout_ctx.record_transition = lambda **transition: transitions.append(transition)

    def observation_messages(obs, **kwargs):
        obs[1]['messages'] = [len(transitions)]
        return obs

    env.rollout_ctx.finalize_obs = observation_messages
    env.rollout_ctx.on_attempt_reset = observation_messages
    tap = '<tool_call>{"name":"Tap","arguments":{"x":3}}</tool_call>'

    def delivery(action, reward, time, ended=False):
        sent = action is not None
        receipt = dict(vision_op='run_controller', policy_id='published-id',
                       status='terminal' if ended else 'completed', sent_to_unity=sent,
                       logical_actions_delta=int(sent), started_sim_time=time - .1, ended_sim_time=time)
        realtime = dict(terminal=ended, terminal_reward=0.0)
        result = (
            {1: {'step_msg': 'recorded delivery'}},
            {1: reward},
            {1: ended, '__all__': ended},
            {'fast_policy': receipt, 'realtime': realtime},
        )
        return result, {1: action} if sent else {}, 'fast'

    deliveries = iter([
        delivery(_PING, .25, .1),
        delivery(tap, .5, .2),
        delivery(None, .125, .3, ended=terminal),
    ])
    env.sub_env.replay_realtime_v2_delivery = lambda info: next(deliveries)
    source = {'actions': {}, 'turn_index': 0, 'info': {'controller': {'steps': [{'reward': {1: 99}}] * 3}}}
    obs, reward, done, info = env.replay_realtime_v2_turn(source, 3)

    assert obs[1]['messages'] == [1, 2, 3]
    assert reward == {1: .875} and not done['__all__']
    assert [entry['code_act'] for entry in transitions] == [
        {1: {'action': _PING, 'assistant': None}},
        {1: {'action': tap, 'assistant': None}},
        {},
    ]
    controller = info['controller']
    assert controller['sent'] == controller['logical_actions_delta'] == 2
    assert [item['reward'][1] for item in controller['steps']] == [.25, .5, .125]
    assert info['attempt']['auto_reset'] == info['attempt']['done'] == terminal
    assert not info['attempt']['success']
    assert env.current_attempt_index == (2 if terminal else 1)
    assert env._attempt_step == (0 if terminal else 2)
    if terminal:
        assert obs[1]['step_msg'] == 'reset-1'


def test_replay_rejects_source_and_tape_disagreement():
    env = make_env([])
    env.rollout_ctx.msg_ctx = SimpleNamespace(append_only=False)
    source = {'actions': {}, 'turn_index': 0, 'info': {'controller': {'steps': [{}, {}]}}}
    with pytest.raises(ValueError, match='controller cut count'):
        env.replay_realtime_v2_turn(source, 1)

    result = ({1: {}}, {}, {1: False, '__all__': False}, {})
    env.sub_env.replay_realtime_v2_delivery = lambda info: (result, {1: _PING}, 'ordinary')
    source['info'] = {}
    source['actions'] = {'1': {'action': '<tool_call>{"name":"Other","arguments":{}}</tool_call>'}}
    with pytest.raises(RuntimeError, match='sent action differs'):
        env.replay_realtime_v2_turn(source, 1)


def test_publication_capture_and_invalid_id_do_not_invent_actions(rig):
    env, work = rig.env, rig.work
    program = write(work, _DYNAMIC)
    _, _, _, result = env.publish_policy(workspace=work, entrypoint='policy.py', info=_INFO)
    assert result['publish_policy'] == dict(status='published', policy_id=program.policy_id)
    _, _, _, rejected = env.reject_vision_program(info=_INFO)
    assert rejected['fast_policy']['status'] == 'unknown_policy'
    _, _, _, bad = env.publish_policy(workspace=work, entrypoint='../x.py', info=_INFO)
    assert bad['publish_policy']['status'] == 'invalid_program'
    _, _, _, capture = env.capture_frames(workspace=work, camera_id=0, max_sim_ms=3000, max_frames=3, info=_INFO)
    records = capture['capture_frames']['frames']
    assert capture['capture_frames']['status'] == 'captured'
    assert len(records) == 3 and records[0]['seq'] < records[1]['seq'] < records[2]['seq']
    index = (work.root / records[0]['index']).read_text().splitlines()
    assert [json.loads(line)['file'] for line in index] == [r['file'] for r in records]
    with Image.open(work.root / records[-1]['file']) as frame:
        assert frame.getpixel((0, 0)) == (200, 0, 0)
    assert env._attempt_step == 0 and rig.player.commands == []


def test_publication_quota_error_is_a_replayable_zero_action_receipt(rig):
    env, work = rig.env, rig.work
    work.max_unique_publications = 1
    rig.owner.configure_recording_v2(True)
    env.sub_env.reset()
    first = write(work, _DYNAMIC)
    (work.root / 'policy.py').write_text('def on_sample(*args): return "wait"', encoding='utf-8')
    _, _, _, failed = env.publish_policy(workspace=work, entrypoint='policy.py', info=_INFO)
    notice = failed['publish_policy']
    assert notice['status'] == 'invalid_program'
    assert '1 of 1 unique programs' in notice['runtime_error']
    assert failed['fast_policy']['runtime_error'] == notice['runtime_error']
    assert work.resolve(first.policy_id) is first
    assert env._attempt_step == 0 and not rig.player.commands
    events = validate_replay_v2(rig.owner.export_replay_v2(rig.owner.replay_v2_checkpoint()))
    assert events[-1]['fast_policy']['runtime_error'] == notice['runtime_error']
    assert events[-1]['sent_actions'] == {}


def test_single_trigger_cannot_substitute_a_different_action(rig):
    for source, status in [(_DYNAMIC, 'invalid_action'), ('def on_sample(*args): return "trigger"', 'completed')]:
        _, _, _, out = rig.env.run_fast_policy({1: _PING}, program=write(rig.work, source),
                                               wait_seconds=18, camera_ids=[0], info=_INFO)
        assert out['fast_policy']['status'] == status
    assert len(rig.player.commands) == 1


@pytest.mark.parametrize('decision,status', [
    ("{'name':'Tap','arguments':{'x':True}}", 'invalid_action'),
    ("{'name':'Tap','arguments':{'x':7}}", 'invalid_action'),
    ("{'name':'Tap','arguments':{}}", 'invalid_action'),
    ("{'name':'Other','arguments':{}}", 'rejected_action'),
    ("{'name':'Ping','arguments':{},'extra':3}", 'invalid_action'),
    ("'trigger'", 'invalid_action'),
    ("'finish'", 'finished_without_action'),
])
def test_every_decision_is_validated_before_dispatch(rig, decision, status):
    program = write(rig.work, f'def on_sample(*args): return {decision}')
    _, _, _, out = control(rig, program)
    assert out['controller']['status'] == status and rig.player.commands == []
    assert rig.transitions[0]['code_act'] == {}


def test_controller_requires_valid_budgets_and_current_scope(rig):
    program = write(rig.work, _DYNAMIC)
    _, _, _, out = control(rig, program, revision=2)
    assert out['controller']['status'] == 'rejected_scope'
    assert not rig.player.commands and not rig.work._workers
    for value in (0, 33, True, 1.5):
        with pytest.raises(ValueError):
            control(rig, program, max_actions=value)


def test_invalid_unicode_in_an_ordinary_string_argument_never_reaches_transport(rig):
    rig.env.sub_env._tool_manifest_by_unity_id[1]['tools'][0]['arguments'] = [
        dict(name='caption', type='string', required=True)]
    program = write(rig.work, """def on_sample(*args):
    return {'name': 'Ping', 'arguments': {'caption': chr(0xd800)}}
""")
    _, _, _, info = control(rig, program)
    assert info['controller']['status'] == 'invalid_action'
    assert rig.player.commands == []


def test_rescope_during_action_accounts_completion_but_rejects_next(rig):
    rig.player.rescope = True
    _, reward, _, out = control(rig, write(rig.work, _DYNAMIC))
    assert out['controller']['status'] == 'rejected_scope'
    assert len(rig.player.commands) == 1 and reward == {1: .1}
    assert rig.env._attempt_step == 1


@pytest.mark.parametrize('change,status', [
    ({'actions': ['Tap']}, 'rejected_scope'),
    ({'scope_id': 'new-device'}, 'rejected_scope'),
    ({'values': {'unexpected': 2}}, 'rejected_subscription'),
    ({'camera_id': 1}, 'rejected_subscription'),
])
def test_unannounced_contract_change_fails_closed(rig, change, status):
    rig.player.contract_change = change
    _, _, _, out = control(rig, write(rig.work, _DYNAMIC))
    assert out['controller']['status'] == status and not rig.player.commands
    assert out['fast_policy']['samples'] == 0


def test_controller_stops_after_its_shared_simulation_deadline(rig):
    program = write(rig.work, 'def on_sample(*args): return "wait"')
    _, _, _, out = rig.env.run_controller(program=program, camera_id=0, max_sim_ms=800, max_actions=4, info=_INFO)
    assert out['controller']['status'] == 'no_trigger'
    assert not rig.player.commands and not rig.work._workers


def test_terminal_action_stops_controller_before_auto_reset(rig):
    rig.player.end_on_complete = True
    obs, reward, done, out = control(rig, write(rig.work, _DYNAMIC))
    assert len(rig.player.commands) == 1 and out['attempt']['auto_reset'] and not done['__all__']
    assert reward == {1: .1} and obs[1]['realtime']['episode_epoch'] == 'session-2'
    assert out['controller']['status'] == 'terminal' and not rig.work._workers


def test_terminal_while_capturing_is_delivered_once(rig):
    rig.player.terminal_at = rig.player.advance_count // 3 + 3
    obs, reward, _, out = rig.env.capture_frames(workspace=rig.work, camera_id=0, max_sim_ms=2000,
                                               max_frames=16, info=_INFO)
    assert out['fast_policy']['status'] == 'terminal' and out['attempt']['auto_reset']
    assert reward == {1: -1.} and obs[1]['realtime']['episode_epoch'] == 'session-2'
    assert rig.env.reject_vision_program(info=_INFO)[1] == {}


@pytest.mark.parametrize('source', ['def on_sample(*args): return "wait"', 'import time\ntime.sleep(30)'])
def test_reset_interrupts_waiting_worker_and_revokes_subscription(rig, source):
    program = write(rig.work, source)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(control, rig, program)
        deadline = time.monotonic() + 2.
        while not rig.work._workers and time.monotonic() < deadline:
            time.sleep(.01)
        assert rig.work._workers
        rig.owner.reset()
        with pytest.raises(FastPolicyInterrupted):
            future.result(timeout=2.)
    assert not rig.player.commands and not rig.work._workers
