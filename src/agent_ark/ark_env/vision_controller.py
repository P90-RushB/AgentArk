"""One opt-in vision delegation on the ordinary scoped Func command path."""
from contextlib import ExitStack, nullcontext
import json
from threading import Event
import time

from .background_controller import BACKGROUND_MAX_SIM_MS
from .fast_policy import MAX_WAIT_SECONDS, execute_policy, validate_policy_action
from .fast_policy_rules import FastPolicyError
from .vision_program import VisionProgram, VisionWorkspace


def check_budget(value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'Expected an integer in [1, {maximum}]')


class VisionDelegation:
    """Share one worker and subscription, never a command or an action receipt."""

    def __init__(self, env, operation, *, program=None, workspace=None, limit=1,
                 stop_requested=None, max_wall_seconds=None, background_observations=None):
        manifest = env.fast_policy_manifest()
        if not manifest or manifest['version'] != 2 or manifest.get('input_mode') != 'vision_only':
            raise ValueError('Vision programs require an active v2 vision_only episode')
        self.env = env
        self.operation = operation
        self.dynamic = operation == 'run_controller'
        self.fixed_action = operation == 'run_fast_policy'
        if self.dynamic or self.fixed_action:
            if not isinstance(program, VisionProgram):
                raise ValueError('A published vision program is required')
            workspace = program.workspace
        if operation != 'reject_vision_program' and not isinstance(workspace, VisionWorkspace):
            raise ValueError('An active vision workspace is required')
        self.program, self.workspace, self.limit = program, workspace, limit
        self.stop_requested = stop_requested
        self.max_wait_seconds = BACKGROUND_MAX_SIM_MS / 1000 if stop_requested is not None else MAX_WAIT_SECONDS
        self.max_wall_seconds = max_wall_seconds
        self.background_observations = background_observations
        self.notice = self.cutoff = self.worker = self.last_seq = None
        self.stack = ExitStack()
        self.cancelled = Event()
        self.frames = []
        self.steps = []
        self.messages = []
        self.total = {}
        self.sent = 0

    def bind(self, ml_id, uid, tools, deliver):
        self.ml_id, self.uid = ml_id, uid
        self.tools, self.deliver = tools, deliver

    def cancel(self):
        self.cancelled.set()
        if self.worker is not None:
            self.worker.close()

    def _register(self, worker):
        self.worker = worker
        if self.cancelled.is_set():
            raise FastPolicyError('interrupted', 'The delegation is no longer active.')

    def run(self, camera_ids, wait_seconds, info, *, code_act=None, tail_seconds=0):
        self.unity_actions, self.actions = self.env._build_subenv_action(code_act or {})
        if self.max_wall_seconds is not None:
            self.wall_deadline = time.monotonic() + self.max_wall_seconds
        with self.stack:
            result = self.env.sub_env.run_fast_policy(
                self.actions, source=None, fields=(), camera_ids=camera_ids,
                wait_seconds=wait_seconds, tail_seconds=tail_seconds, info=info, vision=self,
            )
            obs, reward, done, output = self._settle(result)
        receipt = output['fast_policy']
        if self.notice is not None:
            output[self.operation] = (
                {**self.notice, 'status': receipt['status']}
                if self.operation == 'background_controller' else self.notice)
        elif self.frames or self.operation == 'capture_frames':
            output['capture_frames'] = dict(status=receipt['status'], frames=self.frames)
        elif self.dynamic:
            if self.messages:
                obs[self.uid]['messages'] = self.messages
            reward = self.total
            output['controller'] = {
                'policy_id': self.program.policy_id, 'status': receipt['status'],
                'sent': self.sent, 'steps': self.steps,
                'logical_actions_delta': sum(step['logical_actions_delta'] for step in self.steps),
                'started_sim_time': self.steps[0].get('started_sim_time'),
                'ended_sim_time': receipt['ended_sim_time'],
            }
        return obs, reward, done, output

    def execute(self, owner, lease, actions, fields, camera, wait_seconds, tail_seconds):
        start = lease.start_meta['simulation_time']
        if self.cutoff is None:
            self.cutoff = start + wait_seconds
            if self.max_wall_seconds is None:
                self.wall_deadline = time.monotonic() + (wait_seconds + tail_seconds + 10.0) * 3.0
            self.first_seq = lease.start_meta['observation_seq']
            lease.program_camera = camera
        self.allowed = lease.start_extension['actions']
        self.pipe_ms = self.rgb_bytes = self.skips = 0
        receipt = execute_policy(
            owner, lease, actions, None, fields, camera, self.cutoff - start, tail_seconds,
            worker_type=self._acquire, wall_deadline=self.wall_deadline,
        )
        receipt.update(rgb_bytes=self.rgb_bytes, inference_ms=round(self.pipe_ms, 3))
        if receipt['samples']:
            receipt['skipped'] = self.skips
        if self.frames:
            receipt.update(index=self.frames[0]['index'], frames_saved=len(self.frames))
            if receipt['status'] in ('finished_without_action', 'no_trigger'):
                receipt['status'] = 'captured'
        return receipt

    def _acquire(self, _source, **options):
        if not options.get('vision_only'):
            raise FastPolicyError('rejected_subscription', 'Missing vision subscription.')
        if self.program is not None and self.worker is None:
            try:
                self.stack.enter_context(self.workspace.worker(self.program, on_started=self._register))
            except FastPolicyError:
                raise
            except (ValueError, OSError):
                raise FastPolicyError('invalid_program', 'Cannot open the published program.') from None
        return nullcontext(self)

    def evaluate(self, sample, *, rgb, timeout_s):
        # Include frames skipped while an ordinary action was in flight.
        previous = self.last_seq if self.last_seq is not None else self.first_seq
        sample['skipped'] = sample['seq'] - previous - 1
        self.skips += sample['skipped']
        self.last_seq = sample['seq']
        self.rgb_bytes += len(rgb.data)
        if self.operation == 'capture_frames':
            from PIL import Image
            image = Image.frombytes('RGB', (rgb.width, rgb.height), rgb.data)
            try:
                self.frames.append(self.workspace.export_observation(
                    image, seq=sample['seq'], time_s=sample['time_s']))
            except ValueError:
                raise FastPolicyError('capture_error', 'Could not save the current observation.') from None
            return 'finish' if len(self.frames) >= self.limit else 'wait'

        start = time.perf_counter()
        decision = self.worker.evaluate(sample, rgb=rgb, timeout_s=timeout_s)
        self.pipe_ms += (time.perf_counter() - start) * 1000
        if decision in ('wait', 'finish') or self.fixed_action and decision == 'trigger':
            return decision
        if (not self.dynamic or type(decision) is not dict or set(decision) != {'name', 'arguments'}
                or type(decision['name']) is not str or type(decision['arguments']) is not dict):
            raise FastPolicyError('invalid_action', 'Expected one ordinary Func action.')
        if decision['name'] not in self.allowed:
            raise FastPolicyError('rejected_action', 'Action is unavailable in this scope.')
        try:
            text = json.dumps(decision, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            if len(text.encode('utf-8')) > 8192 or '<tool_call>' in text or '</tool_call>' in text:
                raise ValueError()
            action = '<tool_call>' + text + '</tool_call>'
            if validate_policy_action(action, self.tools) != decision['name']:
                raise ValueError()
        except (ValueError, OverflowError, RecursionError):
            raise FastPolicyError('invalid_action', 'Invalid Func arguments.') from None
        self.actions[self.ml_id] = action
        self.unity_actions[self.uid] = {'action': action, 'assistant': None}
        return 'trigger'

    def continue_after(self, receipt):
        receipt['vision_op'] = self.operation
        if self.program is not None:
            receipt['policy_id'] = self.program.policy_id
        if self.notice is not None:
            for key in ('policy_id', 'runtime_error'):
                if key in self.notice:
                    receipt[key] = self.notice[key]
        if receipt['sent_to_unity']:
            self.sent += 1
        if self.stop_requested is not None and self.stop_requested.is_set() and receipt['status'] == 'completed':
            receipt.update(status='background_stopped', action_status='completed')
        return (self.dynamic and receipt['status'] == 'completed' and receipt['sent_to_unity']
                and self.sent < self.limit and receipt['ended_sim_time'] < self.cutoff)

    def commit(self, result, window):
        """Commit each completed, nonterminal action before sampling for the next."""
        self._settle(self.deliver(result, window))

    def _settle(self, result):
        receipt = result[3]['fast_policy']
        actions = dict(self.unity_actions) if receipt['sent_to_unity'] else {}
        transition = self.env._finish_step(actions, *result)
        if self.dynamic:
            obs, reward, done, info = transition
            self.steps.append(dict(receipt, action=actions.get(self.uid, {}).get('action'),
                                   reward=reward, done=done, attempt=info['attempt']))
            for uid, value in reward.items():
                self.total[uid] = self.total.get(uid, 0.0) + value
            ctx = getattr(self.env.rollout_ctx, 'msg_ctx', None)
            delta = getattr(ctx, 'append_only', False) and ctx.return_mode == 'delta'
            if self.background_observations is not None:
                self.background_observations.publish(transition, delta_seat=self.uid if delta else None)
            elif delta:
                self.messages.extend(obs[self.uid].get('messages') or ())
        return transition
