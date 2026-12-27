"""Track explicit background-policy handoffs during an evaluation."""

from agent_ark.ark_env.fast_policy_rules import FastPolicyError
from agent_ark.ark_env.vision_program import VisionRuntimeError
from agent_ark.interaction.application import selected_func

from .fast_policy import REPLACE_BACKGROUND, STATUS_BACKGROUND, STOP_BACKGROUND


class PersistentBackground:
    def __init__(self, env, workspace, choices, limits):
        self.env, self.workspace, self.limits = env, workspace, limits
        self.choices = {choice.spec.name: choice for choice in choices}
        self.pending = None
        self.active = False
        self.cursor = 0
        self.observed = False
        self.latest_obs = None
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

    def observation(self, obs):
        if not self.active:
            return obs
        snapshot = self.env.peek_background_controller(after=self.cursor)
        if snapshot is not None:
            self.cursor = snapshot.cursor
            obs = snapshot.transition[0]
            self.latest_obs = obs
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
        active = ('Background control is running. Use background_controller_status or publish_policy to '
                  'keep it running, replace_background_controller to switch, or stop_background_controller '
                  'before any direct action. The image is from the latest settled observation.'
                  if self.active else '')
        context = '\n'.join(filter(None, (active, self.feedback)))
        self.feedback = ''
        return context

    def done(self):
        return self.active and self.env.background_controller_done()

    def stop(self):
        if not self.active:
            return None
        self.active = False
        transition = self.env.stop_background_controller(after=self.cursor)
        self.latest_obs = None
        self.feedback = 'Background control ended. This observation follows the handoff.'
        return transition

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
            except (ValueError, VisionRuntimeError):
                self.feedback = 'The submitted program could not be published. The current policy is still running.'
                return {'background_status': 'invalid_program'}, None
            self.feedback = f'Published policy_id {program.policy_id}. The current policy is still running.'
            return {'background_status': 'published', 'published_program': program.audit()}, None
        if name == STOP_BACKGROUND:
            return {'background_status': 'stopped'}, self.stop()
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
        transition = self.stop()
        settled = transition[3]
        if settled['attempt'].get('done') or not settled['background_controller']['control_safe']:
            return {'background_status': 'ended'}, transition
        self.arm(request, info)
        self.feedback = f'Switching to published policy_id {program.policy_id} at the confirmed action boundary.'
        return {'background_status': 'replaced', 'replacement_policy_id': program.policy_id}, transition
