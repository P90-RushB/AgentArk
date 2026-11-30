from io import BytesIO

import pytest
from PIL import Image

from agent_ark.ark_eval.run_api_agent import (
    _run_case_rollout,
    _terminal_transition_archive,
    build_model_runtimes,
    evaluate_case,
    maybe_save_eval_trajectory,
    validate_player_feedback_eval_contract,
)
from agent_ark.ark_eval.run_parallel_api_eval import build_parallel_eval_jobs
from agent_ark.ark_eval.trajectory_io import TrajectoryJsonlWriter, load_trajectory_records


CASE = {'case_id': 'motion', 'task_name': 'visible-motion', 'group_seed': 7}


def make_png(color):
    buffer = BytesIO()
    Image.new('RGB', (3, 2), color).save(buffer, format='PNG')
    return buffer.getvalue()


class Env:
    max_attempts = 1
    max_steps_per_attempt = 2
    current_attempt_index = 1

    def __init__(self, finish=None, *, mode='on_demand'):
        self._selected_env_cfg = {'obs_mode': 'video', 'env_wrapper_cfg': {'video_frame_selection': mode}}
        self.finish = finish
        self.steps = []
        self.taken = []
        self.frames = {}

    def reset(self, **kwargs):
        return {0: {'step_msg': 'start'}}, {}

    def step(self, actions, info):
        self.steps.append(actions[0]['action'])
        step = len(self.steps)
        rgb = (20 * step, 1, 2)
        self.frames = {0: {'attempt': 1, 'step': step, 'cameras': {1: (make_png(rgb),)}}}
        flags = {'success': self.finish == 'success', 'truncated': self.finish == 'truncated'}
        return {0: {'step_msg': 'moved'}}, {0: 1.0}, {'__all__': any(flags.values())}, {
            'attempt': {'index': 1}, 'rollout': flags,
        }

    def take_transition_frames(self):
        self.taken.append(len(self.steps))
        value, self.frames = self.frames, {}
        return value

    def export_finalized_attempts(self, *, prefix_attempts=None):
        return {0: [[{'action': self.steps[-1]}]][:prefix_attempts]}


class Agent:
    def reset(self):
        self.events = ['reset']

    def enable_transition_tools(self, *, realtime=False):
        self.events.append('realtime frame tools enabled' if realtime else 'transition tools enabled')

    def forward_with_details(self, obs):
        assert all(sorted(item) == ['step_msg'] for item in obs.values())
        self.events.append('forward')
        return {0: {'action': 'exact legacy action', 'assistant': 'visible reply'}}

    def publish_transition_frames(self, frames, *, terminal=False):
        self.events.append(('publish', frames[0]['step'], terminal))

    def queue_transition_frames(self, frames):
        self.events.append(('queue', frames[0]['step']))

    def collect_transition_feedback(self, obs, *, agent_idx):
        assert self.events[-1] == ('publish', 1, True)
        return {'status': 'ok', 'kind': 'transition'}

    def collect_player_feedback(self, obs, *, agent_idx):
        return {'status': 'ok', 'kind': 'legacy'}


def runtime(agent, *, feedback=False, transition_review=False):
    return {'name': 'fixture', 'model': 'fixture', 'base_url': None, 'api_key_env': None,
            'agent': agent, 'player_feedback': {'enabled': feedback, 'transition_review': transition_review}}


@pytest.mark.parametrize('finish,limit,turns', [
    ('success', None, 1), ('truncated', None, 1), (None, None, 2), (None, 1, 1),
])
def test_last_eligible_action_is_published_before_all_rollout_endings(finish, limit, turns):
    env, agent, archive = Env(finish), Agent(), []
    result = _run_case_rollout(env, runtime(agent), CASE, _completed_steps_limit=limit,
                               terminal_transition_records=archive)
    assert env.steps == ['exact legacy action'] * turns
    assert env.taken == list(range(1, turns + 1))
    assert agent.events[:2] == ['reset', 'transition tools enabled']
    assert agent.events[2:] == (
        ['forward', ('publish', 1, False)] if turns > 1 else []
    ) + ['forward', ('publish', turns, True)]
    assert archive == [{'turn_index': turns - 1, 'agent_id': 0, 'attempt': 1, 'step': turns,
                        'cameras': {1: (make_png((20 * turns, 1, 2)),)}}]
    assert 'terminal_transition_records' not in result
    assert 'model_trace_images' not in result


def test_terminal_clip_saves_for_agents_without_publication_and_is_independent_of_model_trace(tmp_path):
    env, agent = Env('success'), Agent()
    agent.publish_transition_frames = None
    agent.queue_transition_frames = None
    writer = TrajectoryJsonlWriter(str(tmp_path / 'trajectories.jsonl'))
    image_cfg = {'trajectory_save': {'include_images': True, 'include_agent_trace': False}}
    archive = _terminal_transition_archive(image_cfg, writer)
    result = evaluate_case(env, runtime(agent), CASE, terminal_transition_records=archive)
    assert env.taken == [1]
    assert 'terminal_transition_records' not in result
    assert 'model_trace_images' not in result

    opts = {'env': env, 'result': result, 'case': CASE, 'model_runtime': runtime(agent), 'writer': writer,
            'terminal_transition_records': archive}
    record = maybe_save_eval_trajectory(eval_cfg=image_cfg, **opts)
    assert 'agent_trace' not in record
    assert record['terminal_transition_records'] == archive
    saved = load_trajectory_records(str(writer.path))[0]['terminal_transition_records']
    assert saved[0]['cameras']['1'] == [make_png((20, 1, 2))]

    no_images_cfg = {'trajectory_save': {'include_images': False}}
    no_prefix_cfg = {'trajectory_save': {'include_images': True, 'prefix_attempts': 0}}
    assert _terminal_transition_archive(no_images_cfg, writer) is None
    assert _terminal_transition_archive(image_cfg, None) is None
    for cfg in (no_images_cfg, no_prefix_cfg):
        assert 'terminal_transition_records' not in maybe_save_eval_trajectory(eval_cfg=cfg, **opts)


def test_realtime_terminal_archive_retains_sample_times(tmp_path):
    class RealtimeEnv(Env):
        def __init__(self):
            super().__init__('truncated')
            self._selected_env_cfg.update(execution_mode='realtime', obs_mode='decision', capture_interval=0)

        def step(self, actions, info):
            result = super().step(actions, info)
            self.frames[0].update(kind='realtime_window', history_truncated=False, timeline={
                1: ({'observation_seq': 17, 'simulation_time_seconds': 4.2, 'simulation_tick': 210},),
            })
            return result

    env, agent, archive = RealtimeEnv(), Agent(), []
    writer = TrajectoryJsonlWriter(str(tmp_path / 'trajectories.jsonl'))
    result = evaluate_case(env, runtime(agent), CASE, terminal_transition_records=archive)
    maybe_save_eval_trajectory(env=env, result=result, case=CASE, model_runtime=runtime(agent), writer=writer,
                               eval_cfg={'trajectory_save': {'include_images': True}},
                               terminal_transition_records=archive)
    assert agent.events == ['reset', 'realtime frame tools enabled', 'forward', ('publish', 1, True)]
    saved, = load_trajectory_records(str(writer.path))[0]['terminal_transition_records']
    assert saved['kind'] == 'realtime_window' and saved['history_truncated'] is False
    assert saved['timeline'] == {'1': list(archive[0]['timeline'][1])}
    assert saved['cameras']['1'] == [make_png((20, 1, 2))]


def test_terminal_feedback_uses_transition_tools_only_for_opt_in_tasks():
    env, agent = Env('success'), Agent()
    result = evaluate_case(env, runtime(agent, feedback=True, transition_review=True), CASE)
    assert result['player_feedback']['kind'] == 'transition'

    env, agent = Env('success'), Agent()
    legacy_feedback = evaluate_case(env, runtime(agent, feedback=True), CASE)
    assert legacy_feedback['player_feedback']['kind'] == 'legacy'

    env, agent = Env('success', mode='decision_only'), Agent()
    legacy = evaluate_case(env, runtime(agent, feedback=True), CASE)
    assert legacy['player_feedback']['kind'] == 'legacy'
    assert agent.events == ['reset', 'forward']
    assert env.taken == []


def test_transition_feedback_uses_the_serial_and_parallel_model_contract(tmp_path):
    model = {'name': 'test-player', 'model': 'fixture-model', 'provider': 'codex', 'agent_type': 'simple',
             'player_feedback': {'enabled': True, 'transition_review': True},
             'simple_agent': {'tools': {'enabled': True, 'workspace_parent': str(tmp_path)}}}
    config = {'trajectory_save': {'enabled': True, 'include_images': True, 'condition': 'all',
                                  'output_path': str(tmp_path / 'trajectories.jsonl')}}
    validate_player_feedback_eval_contract([model], config)
    runtime = build_model_runtimes([model])[0]
    try:
        assert runtime['agent'].tools_enabled
        assert runtime['player_feedback'] == {'enabled': True, 'transition_review': True}
        assert runtime['codex_context_mode'] == 'isolated'
        job = build_parallel_eval_jobs([CASE], [model])[0]
        assert job['evaluation_identity'] == runtime['evaluation_identity']
        control = {**model, 'player_feedback': {'enabled': False}}
        control_job = build_parallel_eval_jobs([CASE], [control])[0]
        assert job['evaluation_identity'] != control_job['evaluation_identity']
    finally:
        runtime['agent'].close()

    for override, message in (
        ({'provider': 'openai'}, 'requires provider: codex'),
        ({'agent_type': 'codex', 'simple_agent': {}}, 'agent_type: simple'),
        ({'simple_agent': {}}, 'simple_agent.tools.enabled'),
        ({'player_feedback': {'enabled': False, 'transition_review': True}}, 'requires player_feedback.enabled'),
        ({'player_feedback': {'enabled': True, 'transition_review': 'true'}}, 'must be boolean'),
    ):
        invalid = {**model, **override}
        with pytest.raises(ValueError, match=message):
            build_model_runtimes([invalid])
        with pytest.raises(ValueError, match=message):
            validate_player_feedback_eval_contract([invalid], config)

    with pytest.raises(ValueError, match='does not implement CodexAgent player_feedback'):
        build_model_runtimes([{**model, 'player_feedback': {'enabled': True}}])
    with pytest.raises(ValueError, match='player_observation_modality: multimodal'):
        validate_player_feedback_eval_contract([model], {**config, 'player_observation_modality': 'text'})
