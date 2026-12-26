"""Realtime transport fields and Unity task feedback are independent sources."""

from copy import deepcopy

import pytest
from PIL import Image

from agent_ark.ark_env.ark_env import ArkRolloutContext
from agent_ark.ark_env.context_manager import MessageContext


REALTIME = {'protocol_version': 1, 'episode_epoch': 'episode-1'}
CLOCK = '<realtime_context>Observation 12, command applied.</realtime_context>'
FAST = '<fast_policy_receipt>status=completed command_seq=11</fast_policy_receipt>'
REJECTED = '<action_feedback>The submitted action was not executed.</action_feedback>'


def _context():
    return MessageContext({'enabled': True, 'max_images_per_section': 0})


def _user_text(messages):
    parts = messages[-1]['content']
    return '\n'.join(part['text'] for part in parts if part.get('type') == 'text')


def _step_text(obs):
    return _user_text(_context().build_step_messages({
        'action': 'move', 'reward': 0.0, 'done': False, 'next_obs': obs,
    }))


def test_realtime_transport_context_preserves_each_unmirrored_task_event():
    original = {
        'realtime': REALTIME,
        'step_context': '\n'.join((CLOCK, FAST, REJECTED)),
        'step_msg': [
            '<step_context>Wrist motion complete. Actual wrist in body metres (0.273, 1.127, 0.576).</step_context>',
            '<step_context>A paid ball was launched.</step_context>',
            '<observation_context>Robot status changed.</observation_context>',
            'Public note between events.',
            '<step_context>Wrist stopped short. Actual wrist in body metres (0.269, 1.098, 0.569).</step_context>',
            '<robot_state>{"state":"normal"}</robot_state>',
        ],
    }
    snapshot = deepcopy(original)
    text = _step_text(original)
    for part in (CLOCK, FAST, REJECTED, 'Wrist motion complete.', 'A paid ball was launched.',
                 'Robot status changed.', 'Public note between events.', 'Wrist stopped short.',
                 '<robot_state>{"state":"normal"}</robot_state>'):
        assert text.count(part) == 1, part
    assert text.index('Wrist motion complete.') < text.index('A paid ball was launched.')
    assert text.index('A paid ball was launched.') < text.index('Robot status changed.')
    assert text.index('Robot status changed.') < text.index('Public note between events.') < text.index('Wrist stopped short.')
    assert original == snapshot


@pytest.mark.parametrize('mirror', ['B', 'A\nB\nA', 'A\n\nB\n\nA'])
def test_realtime_mirrored_task_events_keep_raw_event_order_and_multiplicity(mirror):
    obs = {
        'realtime': REALTIME,
        'step_context': f'{mirror}\n{CLOCK}\n{FAST}',
        'step_msg': ['<step_context>A</step_context>', 'plain note', '<step_context>B</step_context>',
                     '<step_context>A</step_context>'],
    }
    text = _context()._observation_text_from_obs(obs)
    assert text == (
        f'Step context:\n{CLOCK}\n{FAST}\n\n'
        'Step context:\nA\n\nplain note\n\nStep context:\nB\n\nStep context:\nA'
    )


def test_realtime_matching_is_same_tag_and_complete_content():
    obs = {
        'realtime': REALTIME,
        'step_context': f'Wrist moved farther.\n{CLOCK}',
        'observation_context': 'Same words',
        'step_msg': ['<step_context>Wrist moved.</step_context>',
                     '<step_context>Same words</step_context>'],
    }
    text = _context()._observation_text_from_obs(obs)
    assert 'Wrist moved farther.' in text
    assert 'Step context:\nWrist moved.' in text
    assert text.count('Same words') == 2  # Different semantic tags, not a mirror.


def test_realtime_preserves_nested_feedback_and_removes_static_prompt():
    obs = {
        'realtime': REALTIME,
        'step_context': f'Secret-looking but public event.\n{CLOCK}',
        'step_msg': '<task_prompt>STATIC <step_context>Secret-looking but public event.</step_context></task_prompt>'
                    '<tool_manifest>MANIFEST</tool_manifest><code_wrapper>WRAPPER</code_wrapper>'
                    '<step_context>Outer event <observation_context>Inner event</observation_context>'
                    '<custom_feedback>Extra information</custom_feedback></step_context>',
    }
    text = _context()._observation_text_from_obs(obs)
    assert text.count('Secret-looking but public event.') == 1
    assert 'STATIC' not in text and 'MANIFEST' not in text and 'WRAPPER' not in text
    assert 'Outer event' in text and 'Inner event' in text
    assert '<custom_feedback>Extra information</custom_feedback>' in text


@pytest.mark.parametrize('limit, expect_goal', [(None, True), (6000, False), (12000, False), (24000, True)])
def test_long_task_prompt_leaves_room_for_reset_context_by_default(limit, expect_goal):
    cfg = {'enabled': True}
    if limit is not None:
        cfg['text_max_chars'] = limit
    context = MessageContext(cfg)
    prompt = 'Tool description. ' * 750
    obs = {
        'realtime': REALTIME,
        'task_prompt': prompt,
        'reset_context': 'Goal: blue=2',
        'step_msg': prompt + '\n<reset_context>Goal: blue=2</reset_context>',
    }
    text = _user_text(context.build_chat_messages(obs, history_episodes=[], current_episode_steps=[]))
    assert ('Goal: blue=2' in text) is expect_goal
    assert ('...[truncated]' in text) is not expect_goal


def test_realtime_reset_context_mirror_keeps_existing_order():
    obs = {
        'realtime': REALTIME,
        'task_prompt': 'Static task.',
        'reset_context': 'Goal: blue=2',
        'step_context': CLOCK,
        'step_msg': 'Static task.\n\n<reset_context>Goal: blue=2</reset_context>',
    }
    context = _context()
    assert context._observation_text_from_obs(obs) == f'Reset context:\nGoal: blue=2\n\nStep context:\n{CLOCK}'
    text = _user_text(context.build_chat_messages(obs, history_episodes=[], current_episode_steps=[]))
    assert text.count('Static task.') == 1 and text.count('Goal: blue=2') == 1
    assert text.index('Goal: blue=2') < text.index(CLOCK)


@pytest.mark.parametrize('mirror, raw_events, expected', [
    ('B', ['<reset_context>A</reset_context>', '<reset_context>B</reset_context>',
           '<reset_context>A</reset_context>'],
     ['Reset context:\nA', 'Reset context:\nB', 'Reset context:\nA']),
    ('A\n\nB', ['<reset_context>A</reset_context>', '<step_context>X</step_context>',
                 '<reset_context>B</reset_context>'],
     ['Reset context:\nA', 'Step context:\nX', 'Reset context:\nB']),
])
def test_realtime_nonleading_or_interleaved_reset_mirrors_preserve_event_order(mirror, raw_events, expected):
    obs = {'realtime': REALTIME, 'reset_context': mirror,
           'step_context': CLOCK, 'step_msg': raw_events}
    assert _context()._observation_text_from_obs(obs) == '\n\n'.join([f'Step context:\n{CLOCK}', *expected])


def test_realtime_unusual_tag_spelling_cannot_raise_or_discard_feedback():
    obs = {'realtime': REALTIME, 'step_context': CLOCK,
           'step_msg': '<ſtep_context>Feedback with unusual tag spelling.</ſtep_context>'}
    text = _context()._observation_text_from_obs(obs)
    assert CLOCK in text and 'Feedback with unusual tag spelling.' in text


@pytest.mark.parametrize('metadata', [None, {}, {'other': 'sync'}, {'protocol_version': 1}])
def test_synchronous_context_format_is_unchanged_without_realtime_handshake(metadata):
    obs = {'step_context': 'Structured message.',
           'step_msg': ['<step_context>Raw context.</step_context>', 'Plain note.']}
    if metadata is not None:
        obs['realtime'] = metadata
    assert _context()._observation_text_from_obs(obs) == 'Step context:\nStructured message.\n\nPlain note.'


@pytest.mark.parametrize('retain_images', [True, False])
def test_realtime_delta_and_attempt_reset_keep_terminal_feedback_with_either_image_policy(retain_images):
    cfg = {
        'max_attempts': 2, 'max_steps_per_attempt': 3,
        'env_wrapper_cfg': {'context_manager': {
            'history': {'max_history_attempts': 2, 'retain_images': retain_images, 'bucket_mode': 'none'},
            'messages': {'enabled': True, 'append_only': True, 'only_return_messages': True, 'return_mode': 'delta'},
        }},
    }

    def make_obs(sequence, text, *, reset=False, terminal=False):
        meta = {**REALTIME, 'observation_seq': sequence, 'terminal': terminal}
        obs = {'realtime': meta, 'step_context': CLOCK, 'vis': [[Image.new('RGB', (2, 2))]]}
        if reset:
            obs.update(task_prompt='Task prompt.', reset_context=text,
                       step_msg=f'Task prompt.\n<reset_context>{text}</reset_context>')
        else:
            obs['step_msg'] = f'<step_context>{text}</step_context>'
        return {0: obs}

    rollout = ArkRolloutContext()
    initial = rollout.on_reset(cfg, make_obs(1, 'Initial attempt.', reset=True))
    assert _user_text(initial[0]['messages']).count('Initial attempt.') == 1
    move = make_obs(2, 'Actual wrist reached target.')
    rollout.record_transition(move, {0: 'move'}, {0: .25}, {0: False})
    messages = rollout.finalize_obs(deepcopy(move))[0]['messages']
    assert _user_text(messages).count('Actual wrist reached target.') == 1
    terminal = make_obs(3, 'Target achieved.', terminal=True)
    rollout.record_transition(terminal, {0: 'press'}, {0: .75}, {0: True})
    rollout.finalize_attempt([0])
    reset = rollout.on_attempt_reset(cfg, make_obs(4, 'Next attempt.', reset=True),
                                     current_attempt_index=1, next_attempt_index=2)
    text = _user_text(reset[0]['messages'])
    assert text.count('Target achieved.') == 1 and text.count('Next attempt.') == 1
    assert text.index('Target achieved.') < text.index('Next attempt.')
