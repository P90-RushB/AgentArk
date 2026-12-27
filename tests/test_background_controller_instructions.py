"""Model-facing compatibility for foreground and persistent controllers."""

from hashlib import sha256
import json

import pytest

from agent_ark.ark_eval.fast_policy import (
    START_BACKGROUND, build_application_choices, eval_fast_policy_options, eval_task_resume_name,
)
from test_application_choices import EVALUATION, MANIFEST, OVERRIDES


def _case(vision_program, *, task_exercise=False):
    return eval_fast_policy_options(
        {**EVALUATION, 'vision_program': vision_program},
        {'env_config_overrides': OVERRIDES},
        task_exercise=task_exercise,
    )


def _choices(profile):
    return build_application_choices(MANIFEST, profile['fast_policy_eval'].get('vision_program'))


def _instruction_digest(choices):
    fields = [(choice.spec.name, choice.spec.description, choice.spec.parameters_json,
               choice.instructions, choice.objective) for choice in choices]
    return sha256(json.dumps(fields, separators=(',', ':')).encode()).hexdigest()


@pytest.mark.parametrize(('config', 'task_exercise', 'baseline'), [
    pytest.param({}, False, '24460117dc81c16fcb9e3ad11ad6ded658cb07ec7f1220fd6b783be8eea1d26d', id='foreground'),
    pytest.param({'mode': 'trigger', 'max_actions_per_delegation': 1}, False,
                 '8688429f846989d10ca7a4caba94d7c7fa44cdda6006d2e4fd9e7f4143668a68', id='trigger'),
    pytest.param({'exercise_program': True}, False,
                 'ae5e06adda25039bae733d75e0a63bdbbe768b8bef82835fc66f78d3f7b582f3', id='operator-exercise'),
    pytest.param({'exercise_program': True}, True,
                 '40c0f2cbc86187c1382bdc0575a35f96e0b9969ad749b2a204548d2b6e20dd86', id='task-exercise'),
    pytest.param({'enabled': False}, False, '7aa88fd3af4bd069d21a559ba6465186f1d8649a3bf5cef63ef9e3938460ecb8',
                 id='vision-disabled'),
])
def test_disabled_background_keeps_existing_model_visible_bytes(config, task_exercise, baseline):
    vision = {**EVALUATION['vision_program'], **config}
    omitted = _case(vision, task_exercise=task_exercise)
    disabled = _case({**vision, 'background_controller': {'enabled': False}}, task_exercise=task_exercise)
    assert disabled == omitted
    assert _instruction_digest(_choices(omitted)) == baseline
    assert _instruction_digest(_choices(disabled)) == baseline


def test_opted_in_choices_explain_wait_finish_and_host_limits():
    vision = {**EVALUATION['vision_program'], 'exercise_program': True}
    case = _case({**vision, 'background_controller': {'enabled': True}})
    enabled = {choice.spec.name: choice for choice in _choices(case)}
    foreground = {choice.spec.name: choice for choice in _choices(_case(vision))}
    publication = enabled['publish_policy']
    guidance = publication.instructions.removeprefix(foreground['publish_policy'].instructions)
    assert 'let the host enforce routine time and action limits' in guidance
    assert 'Return "wait" during temporary uncertainty' in guidance
    assert 'Return "finish" when you intentionally want to hand back control' in guidance
    assert 'Once ready for ongoing control, use start_background_controller.' in enabled['run_controller'].objective
    assert 'Use this foreground tool for bounded trials' in enabled['run_controller'].instructions
    assert 'the policy returns "finish"' in enabled[START_BACKGROUND].instructions
    for name, choice in foreground.items():
        assert enabled[name].spec == choice.spec


def test_background_prompt_separates_new_model_runs_from_legacy_resume_results():
    case = _case({**EVALUATION['vision_program'], 'background_controller': {'enabled': True}})
    policy = case['fast_policy_eval']
    program = dict(policy['vision_program'])
    assert program.pop('background_prompt_version') == 1
    legacy = {**case, 'fast_policy_eval': {**policy, 'vision_program': program}}
    assert eval_task_resume_name('Task', case) != eval_task_resume_name('Task', legacy)
