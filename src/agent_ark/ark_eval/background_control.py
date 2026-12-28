"""Track explicit background-policy handoffs during an evaluation."""

from agent_ark.ark_env.fast_policy_rules import FastPolicyError
from agent_ark.ark_env.vision_program import VisionPublicationError, VisionRuntimeError
from agent_ark.interaction.application import selected_func

from .fast_policy import REPLACE_BACKGROUND, STATUS_BACKGROUND, STOP_BACKGROUND


_END_REASONS = {
    'finished_without_action': 'the policy returned "finish"',
    'terminal': 'the attempt ended',
    'rejected_epoch': 'the attempt changed',
    'rejected_scope': 'the authorized scope changed or ended',
    'rejected_not_ready': 'the authorized scope was no longer ready',
    'rejected_subscription': 'the observation subscription was invalid',
    'no_trigger': 'the simulation time limit was reached',
    'wall_timeout': 'the wall-clock time limit was reached',
    'delegation_budget': 'the environment policy delegation budget was exhausted',
    'worker_timeout': 'the Python policy worker timed out',
    'worker_error': 'the Python policy worker failed',
    'invalid_program': 'the published policy could not run',
    'invalid_runtime': 'the approved Python runtime was rejected',
    'rule_error': 'the policy callback failed',
    'observation_stalled': 'the observation stream stalled',
    'invalid_action': 'the policy returned an invalid action',
    'rejected_action': 'the policy chose an action outside the authorized scope',
    'rejected_expired': 'the proposed action expired before dispatch',
    'dispatch_failed': 'the physical action could not be dispatched',
    'action_in_flight': 'the last physical action could not be confirmed',
}


class PersistentBackground:
    def __init__(self, env, workspace, choices, limits):
        self.env, self.workspace, self.limits = env, workspace, limits
        self.choices = {choice.spec.name: choice for choice in choices}
        self.pending = None
        self.active = False
        self.cursor = 0
        self.observed = False
        self.latest_obs = None
        self.sent_at_observation = None
        self.feedback = ''

    def arm(self, request, info):
        self.pending = (request, info.get('expected_epoch'), info.get('fast_policy_scope_revision'))

    def start(self, info, manifest):
        if self.pending is None:
            return
        request, epoch, revision = self.pending
        self.pending = None
        if (not manifest.get('ready') or revision != manifest['scope_revision']
                or epoch != info.get('expected_epoch') or request['camera_id'] not in manifest['cameras']):
            self.feedback = 'Background control did not start because the approved scope is no longer active.'
            return
        self.env.start_background_controller(
            program=self.workspace.resolve(request['policy_id']),
            camera_id=request['camera_id'], **self.limits, info=info,
        )
        self.active = True
        self.cursor = 0
        self.observed = False
        self.latest_obs = None
        self.sent_at_observation = None

    def observation(self, obs):
        if not self.active:
            return obs
        snapshot = self.env.peek_background_controller(after=self.cursor)
        if snapshot is not None:
            self.cursor = snapshot.cursor
            obs = snapshot.transition[0]
            self.latest_obs = obs
            # Each prior cut in this session is a completed sent command. The
            # latest cut can also be the unsent result that ended the session.
            self.sent_at_observation = self.cursor - int(not snapshot.transition[3]['fast_policy']['sent_to_unity'])
        elif self.observed:
            if self.latest_obs is not None:
                obs = self.latest_obs
            ctx = getattr(self.env.rollout_ctx, 'msg_ctx', None)
            if getattr(ctx, 'append_only', False) and ctx.return_mode == 'delta':
                obs = {uid: {**view, 'messages': []} if 'messages' in view else view
                       for uid, view in obs.items()}
        self.observed = True
        return obs

    def status_context(self):
        context = []
        if self.active:
            if self.done():
                context.append('Background control has finished. Request background_controller_status '
                               'to collect the handoff before any direct action.')
            else:
                context.append('Background control is running. Use background_controller_status or publish_policy to '
                               'keep it running, replace_background_controller to switch, or stop_background_controller '
                               'before any direct action. The image is from the latest settled observation.')
            actions = self.limits['max_actions']
            if self.sent_at_observation is None:
                progress = f'The session allows {actions} commands. No background command has settled in this view yet.'
            else:
                progress = f'{self.sent_at_observation} of {actions} commands were sent by the latest settled observation.'
            context.append(f'{progress} The session limits are {self.limits["max_sim_ms"] / 1000:g} simulation seconds '
                           f'and {self.limits["max_wall_seconds"]:g} wall-clock seconds.')
        if self.feedback:
            context.append(self.feedback)
        self.feedback = ''
        return '\n'.join(context)

    def done(self):
        return self.active and self.env.background_controller_done()

    def stop(self, *, requested_by=None):
        if not self.active:
            return None
        self.active = False
        transition = self.env.stop_background_controller(after=self.cursor)
        self.latest_obs = None
        self.feedback = self._end_context(transition[3], requested_by)
        return transition

    def _end_context(self, info, requested_by):
        controller = info['controller']
        status = controller['status']
        sent = controller['sent']
        start = controller.get('started_sim_time')
        end = controller.get('ended_sim_time')
        if info.get('attempt', {}).get('done'):
            reason = _END_REASONS['terminal']
        elif status == 'background_stopped':
            if requested_by == REPLACE_BACKGROUND:
                reason = 'the model requested a replacement'
            elif requested_by == STOP_BACKGROUND:
                reason = 'the model requested a stop'
            else:
                reason = 'the runner stopped the controller'
        elif status == 'completed' and sent >= self.limits['max_actions']:
            reason = 'the command limit was reached'
        elif (status == 'completed' and start is not None and end is not None
              and end >= start + self.limits['max_sim_ms'] / 1000):
            reason = _END_REASONS['no_trigger']
        else:
            reason = _END_REASONS.get(status)
        message = f'Background control ended because {reason}.' if reason else 'Background control ended.'
        return (f'{message} The session sent {sent} of its {self.limits["max_actions"]} allowed commands. '
                'This observation follows the handoff.')

    def _selection(self, code_act):
        if len(code_act) != 1:
            return None, None
        payload, = code_act.values()
        selection = payload.get('action_selection') if isinstance(payload, dict) else None
        if type(selection) is not dict or set(selection) != {'name', 'arguments'}:
            return None, None
        name, args = selection['name'], selection['arguments']
        if (type(name) is not str or name not in (STATUS_BACKGROUND, 'publish_policy', REPLACE_BACKGROUND, STOP_BACKGROUND)
                or type(args) is not dict or name not in self.choices):
            return None, None
        try:
            action, request = self.choices[name].normalize(args)
        except ValueError:
            return None, None
        if payload.get('action') != selected_func(action):
            return None, None
        return name, request

    def select(self, code_act, info):
        """Choose a host-only operation, or explicitly collect a completed session."""
        if self.done():
            return {'background_status': 'ended'}, self.stop()

        name, request = self._selection(code_act)
        if name == STATUS_BACKGROUND:
            return {'background_status': 'running'}, None
        if name == 'publish_policy':
            try:
                program = self.workspace.publish(**request)
            except VisionPublicationError as exc:
                self.feedback = f'{exc} The current policy is still running.'
                return {'background_status': 'invalid_program', 'runtime_error': str(exc)}, None
            except (ValueError, VisionRuntimeError):
                self.feedback = 'The submitted program could not be published. The current policy is still running.'
                return {'background_status': 'invalid_program'}, None
            self.feedback = f'Published policy_id {program.policy_id}. The current policy is still running.'
            return {'background_status': 'published', 'published_program': program.audit()}, None
        if name == STOP_BACKGROUND:
            return {'background_status': 'stopped'}, self.stop(requested_by=STOP_BACKGROUND)
        if name == REPLACE_BACKGROUND:
            return self._replace(request, info)
        self.feedback = 'That choice was not sent. Request stop_background_controller before direct actions.'
        return {'background_status': 'rejected_active'}, None

    def _replace(self, request, info):
        try:
            program = self.workspace.resolve(request['policy_id'])
        except ValueError:
            self.feedback = 'The replacement policy_id is unknown. The current policy is still running.'
            return {'background_status': 'unknown_policy'}, None
        try:
            # Check actual imports, interpreter and callback startup while
            # ownership still belongs to the old controller.
            with self.workspace.worker(program):
                pass
        except (FastPolicyError, OSError, ValueError):
            self.feedback = 'The replacement script could not start. The current policy keeps its control lease.'
            return {'background_status': 'invalid_program'}, None
        if self.done():
            return {'background_status': 'ended'}, self.stop()
        manifest = self.env.fast_policy_manifest()
        if (not manifest or not manifest.get('ready') or request['camera_id'] not in manifest['cameras']
                or manifest['scope_revision'] != info.get('fast_policy_scope_revision')):
            self.feedback = 'The requested replacement is outside the current controller scope.'
            return {'background_status': 'rejected_scope'}, None
        transition = self.stop(requested_by=REPLACE_BACKGROUND)
        settled = transition[3]
        if settled['attempt'].get('done') or not settled['background_controller']['control_safe']:
            return {'background_status': 'ended'}, transition
        self.arm(request, info)
        self.feedback += f' Switching to published policy_id {program.policy_id} at the confirmed action boundary.'
        return {'background_status': 'replaced', 'replacement_policy_id': program.policy_id}, transition
