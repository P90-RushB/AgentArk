"""Model-facing feedback for opted-in background control."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_ark.ark_env.background_controller import BackgroundSnapshot
from agent_ark.ark_eval.background_control import PersistentBackground
from agent_ark.ark_eval.fast_policy import REPLACE_BACKGROUND, STATUS_BACKGROUND, STOP_BACKGROUND
from agent_ark.ark_eval.fast_replay import fast_replay_cut_counts
from agent_ark.ark_eval.run_api_agent import evaluate_case
from test_background_controller import (_ScriptedPlanner, _choice, _planner_inputs, _wait_for, planner_rig,
                                        rig)  # noqa: F401
from test_vision_controller import _PING


LIMITS = {'max_sim_ms': 120000, 'max_wall_seconds': 180, 'max_actions': 128}


@pytest.mark.parametrize('status,sent,end,attempt_done,requested_by,feedback', [
    ('finished_without_action', 46, 160.6, False, None, 'the policy returned "finish"'),
    ('finished_without_action', 46, 160.6, False, STOP_BACKGROUND, 'the policy returned "finish"'),
    ('background_stopped', 32, 140.0, False, STOP_BACKGROUND, 'the model requested a stop'),
    ('background_stopped', 32, 140.0, False, REPLACE_BACKGROUND, 'the model requested a replacement'),
    ('background_stopped', 32, 140.0, False, None, 'the runner stopped the controller'),
    ('terminal', 32, 140.0, True, REPLACE_BACKGROUND, 'the attempt ended'),
    ('rejected_epoch', 32, 140.0, False, None, 'the attempt changed'),
    ('rejected_scope', 32, 140.0, False, None, 'the authorized scope changed or ended'),
    ('completed', 128, 160.6, False, None, 'the command limit was reached'),
    ('completed', 46, 190.0, False, None, 'the simulation time limit was reached'),
    ('no_trigger', 46, 190.0, False, None, 'the simulation time limit was reached'),
    ('wall_timeout', 18, 155.0, False, None, 'the wall-clock time limit was reached'),
    ('worker_timeout', 46, 160.6, False, None, 'the Python policy worker timed out'),
    ('worker_error', 46, 160.6, False, None, 'the Python policy worker failed'),
])
def test_background_handoff_explains_recorded_reason(status, sent, end, attempt_done, requested_by, feedback):
    info = {'attempt': {'done': attempt_done}, 'controller': {
        'status': status, 'sent': sent, 'started_sim_time': 70.0, 'ended_sim_time': end,
    }}
    transition = ({}, {}, {}, info)
    original = deepcopy(transition)
    env = Mock()
    env.stop_background_controller.return_value = transition
    controller = PersistentBackground(env, None, (), LIMITS)
    controller.active = True

    assert controller.stop(requested_by=requested_by) is transition
    note = controller.status_context()
    assert f'Background control ended because {feedback}.' in note
    assert f'The session sent {sent} of its 128 allowed commands.' in note
    assert transition == original
    assert controller.status_context() == ''
    env.stop_background_controller.assert_called_once_with(after=0)


def test_background_status_reports_progress_at_existing_cuts():
    def snapshot(cursor, sent, finished=False):
        step = {'fast_policy': {'sent_to_unity': sent}}
        return BackgroundSnapshot(cursor, ({1: {'messages': []}}, {}, {}, step), finished)

    env = SimpleNamespace(
        peek_background_controller=Mock(side_effect=[None, snapshot(8, True), snapshot(9, False, True)]),
        background_controller_done=Mock(side_effect=[False, False, True]),
        rollout_ctx=SimpleNamespace(msg_ctx=None),
    )
    controller = PersistentBackground(env, None, (), LIMITS)
    controller.active = True
    controller.observation({})
    note = controller.status_context()
    assert 'The session allows 128 commands.' in note
    assert '120 simulation seconds and 180 wall-clock seconds.' in note
    controller.observation({})
    assert '8 of 128 commands were sent' in controller.status_context()
    controller.observation({})
    note = controller.status_context()
    assert 'Background control has finished.' in note
    assert '8 of 128 commands were sent' in note
    assert [call.kwargs['after'] for call in env.peek_background_controller.call_args_list] == [0, 0, 8]


def test_policy_finish_reaches_next_model_decision_without_new_replay_cut(planner_rig):
    class FinishAfterOne(_ScriptedPlanner):
        @contextmanager
        def application_workspace(self, directory, **_):
            self.directory = Path(directory)
            (self.directory / 'policy.py').write_text(
                'def on_sample(rgb, sample, state):\n'
                '    if state.get("sent"):\n'
                '        return "finish"\n'
                '    state["sent"] = True\n'
                '    return {"name": "Ping", "arguments": {}}\n', encoding='utf8',
            )
            yield

        def respond(self, obs):
            if self.turn == 3:
                _wait_for(self.rig.env.background_controller_done)
                return _choice(STATUS_BACKGROUND)
            assert self.turn == 4
            assert 'the policy returned "finish"' in obs[1]['decision_context']
            return {1: {'action': _PING}}

    result = evaluate_case(planner_rig.env, *_planner_inputs(FinishAfterOne(planner_rig), 4))
    assert result['model_turn_count'] == 4
    assert result['steps'][2]['info']['controller']['status'] == 'finished_without_action'
    assert result['steps'][2]['info']['controller']['sent'] == 1
    assert fast_replay_cut_counts(result) == (1, 1, 2, 1)
