import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_ark.ark_env import fast_policy
from agent_ark.ark_env.ark_sub_env import ArkSubEnv
from agent_ark.ark_env.fast_policy_rules import FastPolicyWorker
from agent_ark.ark_env.realtime import RealtimeWorker, validate_realtime_config
from test_ark_env_rollout_semantics import make_env


_WAIT = "def on_sample(sample, state):\n    return 'wait'"
_TRIGGER = "def on_sample(sample, state):\n    return 'trigger'"
_PING = '<tool_call>{"name":"Ping","arguments":{}}</tool_call>'


@pytest.mark.parametrize("version", (1, 2))
def test_fast_policy_requires_func_and_positive_decision_window(version):
    config = {"execution_mode": "realtime", "action_mode": "func", "time_between_decisions": 1,
              "engine_para": {"time_scale": 1},
              "realtime": {"max_episode_sim_seconds": 120, "fast_policy_version": version}}
    assert validate_realtime_config(config)
    with pytest.raises(ValueError, match="action_mode: func"):
        validate_realtime_config(dict(config, action_mode="code"))
    with pytest.raises(ValueError, match="positive time_between_decisions"):
        validate_realtime_config(dict(config, time_between_decisions=0))


class FakePlayer:
    """Emit three transport heartbeats per observation and a delayed command close."""

    def __init__(self):
        self.clock = threading.Event()
        self.advance_count = 0
        self.epoch = 0
        self.commands = []
        self.logical_actions = 0
        self.close_status = "completed"
        self.accepted = None
        self.completed = None
        self.terminal_at = None
        self.shaping_at = None
        self.invalid_at = ()
        self.camera_enabled = False
        self.camera_allowed = False
        self.opted_in = True
        self.extended = True
        self.freeze_after_accept = False
        self.freeze_after_close = False
        self.acceptance_published = threading.Event()
        self.closed = False
        self.owner_threads = set()

    def reset(self, **kwargs):
        self.owner_threads.add(threading.get_ident())
        self.clock.clear()
        self.epoch += 1
        self.advance_count = 0
        self.accepted = self.completed = None
        self.logical_actions = 0
        obs, _, _, info = self._result(0, 0.0)
        if self.opted_in:
            info["_realtime_worker_fast_interval"] = 0.1
        return obs, info

    def tick(self, command):
        self.owner_threads.add(threading.get_ident())
        time.sleep(0.006)
        previous = self.advance_count // 3
        frozen = (self.freeze_after_accept and self.accepted is not None) or (
            self.freeze_after_close and self.completed is not None
        )
        if self.clock.is_set() and not frozen:
            self.advance_count += 1
        index = self.advance_count // 3
        if command is not None:
            self.commands.append(deepcopy(command))
            self.accepted = (command["command_seq"], index)
            self.logical_actions += 1
        if self.accepted is not None and index >= self.accepted[1] + 3:
            self.completed = (self.accepted[0], self.accepted[1] + 3)
        if self.accepted is not None:
            self.acceptance_published.set()
        reward = 0.0
        if index != previous:
            if index == self.shaping_at:
                reward += 2.0
            if index == self.terminal_at:
                reward -= 1.0
        return self._result(index, reward)

    def close(self):
        self.owner_threads.add(threading.get_ident())
        self.closed = True

    def _result(self, index, reward):
        terminal = index == self.terminal_at
        metadata = {
            "protocol_version": 1, "episode_epoch": f"session-{self.epoch}",
            "observation_seq": index + 1, "simulation_tick": index * 5,
            "simulation_time": index / 10, "terminal": terminal, "terminal_reward": -1.0 if terminal else 0.0,
            "logical_actions": self.logical_actions, "command_status": "applied" if self.accepted else "idle",
            "last_command_seq": self.accepted[0] if self.accepted else 0,
            "last_applied_command_seq": self.accepted[0] if self.accepted else 0,
            "last_applied_command_tick": self.accepted[1] * 5 if self.accepted else None,
            "last_applied_command_time": self.accepted[1] / 10 if self.accepted else None,
        }
        if self.extended:
            metadata["fast_policy"] = {
                "version": 1, "fixed_delta_seconds": 0.02, "max_deadline_ticks": 60,
                "camera_ids": [0] if self.camera_allowed else [],
                "fields": {"orbit_deg": {"type": "number", "unit": "deg", "visibility": "fast_only"}},
                "values": {"orbit_deg": (350 + 7 * index) % 360} if index not in self.invalid_at else {},
                "sample_valid": index not in self.invalid_at,
                "action_open": self.accepted is not None and (
                    self.completed is None or self.completed[0] != self.accepted[0]
                ),
                "dispatch_seq": self.accepted[0] if self.accepted else 0,
                "dispatch": "dispatched" if self.accepted else "none",
                "dispatch_tick": self.accepted[1] * 5 if self.accepted else None,
                "dispatch_sim_time": self.accepted[1] / 10 if self.accepted else None,
                "completed_seq": self.completed[0] if self.completed else 0,
                "completion": self.close_status if self.completed else "none",
                "completion_tick": self.completed[1] * 5 if self.completed else None,
                "completion_sim_time": self.completed[1] / 10 if self.completed else None,
            }
        observation = {"realtime": deepcopy(metadata), "step_msg": [f"frame-{index}"]}
        if self.camera_enabled:
            observation["vis"] = [[Image.new("RGB", (2, 2), (200 if index >= 2 else 20, 0, 0))]]
        done = {1: terminal, "__all__": terminal}
        return {1: observation}, ({1: reward} if reward else {}), done, {"realtime": metadata, "truncated": {}}


@pytest.fixture
def bridge(monkeypatch):
    player = FakePlayer()
    worker = RealtimeWorker(player.reset, player.tick, player.close, timeout=2)
    execute = fast_policy.execute_policy

    class ClockedRuleWorker(FastPolicyWorker):
        def __enter__(self):
            player.clock.set()
            return super().__enter__()

    def run(owner, lease, actions, source, *requested):
        return execute(owner, lease, actions, source, *requested, worker_type=ClockedRuleWorker)

    monkeypatch.setattr(fast_policy, "execute_policy", run)
    try:
        yield player, worker
    finally:
        worker.close()
        assert len(player.owner_threads) == 1


def delegate(worker, source, *, fields=(), cameras=(), wait=2.0, tail=0.0, epoch=None):
    info = {} if epoch is None else {"expected_epoch": epoch}
    return worker.run_fast_policy(
        {1: _PING}, source=source, fields=fields, camera_ids=cameras, wait_seconds=wait, tail_seconds=tail, info=info,
    )


def test_scoped_subscription_refuses_ambiguous_seat_mapping():
    from types import SimpleNamespace
    from agent_ark.ark_env.ark_sub_env import ArkSubEnv

    request = {"fast_policy_subscription": {"active": True}}
    for seat_map in ({}, {1: 0, 2: 1}):
        worker = SimpleNamespace(ml_unity_id_map=seat_map)
        with pytest.raises(ValueError, match="one acting Unity seat"):
            ArkSubEnv._realtime_transport_step(worker, request)


def test_scoped_delegation_binds_revision_and_subscribes_only_requested_sensor(monkeypatch):
    class ScopedPlayer(FakePlayer):
        def __init__(self):
            super().__init__()
            self.revision = 0
            self.scope = None
            self.subscription = None
            self.subscriptions = []
            self.echoed_camera = None

        def tick(self, command):
            if command and "fast_policy_subscription" in command:
                request = command["fast_policy_subscription"]
                self.subscriptions.append(request)
                self.subscription = request if request["active"] else None
                command = command if "command_seq" in command else None
            return super().tick(command)

        def _result(self, index, reward):
            obs, rewards, done, info = super()._result(index, reward)
            extension = info["realtime"]["fast_policy"]
            subscription = self.subscription if self.scope else None
            fields = dict(extension["fields"], speed={"type": "number"}) if self.scope else {}
            values = {name: 45 for name in subscription["fields"]} if subscription else {}
            extension.update(version=2, scope_id=self.scope, scope_revision=self.revision,
                             ready=self.scope is not None, actions=["Ping"] if self.scope else [],
                             fields=fields, values=values, sample_valid=bool(subscription),
                             subscription_id=subscription["subscription_id"] if subscription else None,
                             camera_id=self.echoed_camera if subscription else None)
            obs[1]["realtime"] = deepcopy(info["realtime"])
            return obs, rewards, done, info

    player = ScopedPlayer()
    player.camera_enabled = True
    worker = RealtimeWorker(player.reset, player.tick, player.close, timeout=2)
    pack_rgb = fast_policy.pack_rgb

    def require_no_rgb(observations, index):
        assert index is None
        return pack_rgb(observations, index)

    monkeypatch.setattr(fast_policy, "pack_rgb", require_no_rgb)

    def run(revision, source=_TRIGGER, fields=(), cameras=()):
        result, _ = worker.run_fast_policy(
            {1: _PING}, source=source, fields=fields, camera_ids=cameras, wait_seconds=2, tail_seconds=0,
            info={"fast_policy_scope_revision": revision}, action_name="Ping",
        )
        assert "fast_policy" not in result[0][1]["realtime"]
        return result[3]["fast_policy"]

    try:
        worker.reset()
        assert worker.fast_policy_manifest()["scope_id"] is None
        assert run(0)["status"] == "rejected_scope"
        player.revision, player.scope = 1, "cabinet"
        player.clock.set()
        deadline = time.monotonic() + 2
        while worker.fast_policy_manifest()["scope_id"] is None and time.monotonic() < deadline:
            time.sleep(.01)
        manifest = worker.fast_policy_manifest()
        assert set(manifest["fields"]) == {"orbit_deg", "speed"} and manifest["cameras"] == []
        assert run(0)["status"] == "rejected_scope"
        assert run(1, fields=["other_cabinet"])["status"] == "rejected_subscription"
        assert run(1, cameras=[0])["status"] == "rejected_subscription"
        assert not player.commands and not player.subscriptions
        receipt = run(1, fields=["orbit_deg"], source=(
            "def on_sample(sample, state):\n"
            "    if sample['orbit_deg'] == 45:\n"
            "        return 'trigger'\n"
            "    return 'wait'"
        ))
        assert receipt["status"] == "completed" and receipt["logical_actions_delta"] == 1
        assert len(player.commands) == 1
        assert player.commands[0]["scope_revision"] == 1 and player.commands[0]["subscription_id"] == 1
        subscription = player.subscriptions[0]
        assert subscription["active"] and subscription["fields"] == ["orbit_deg"] and subscription["camera_id"] is None
        player.accepted = player.completed = None
        player.camera_allowed = True
        player.echoed_camera = 1
        player.revision, player.scope = 2, "another_cabinet"
        deadline = time.monotonic() + 2
        while worker.fast_policy_manifest()["scope_revision"] != 2 and time.monotonic() < deadline:
            time.sleep(.01)
        assert run(1)["status"] == "rejected_scope" and len(player.commands) == 1
        assert any(not item["active"] for item in player.subscriptions)
        assert run(2, cameras=[0])["status"] == "rejected_subscription"
        assert len(player.commands) == 1
    finally:
        worker.close()


def test_structured_sample_is_private_and_dispatch_waits_for_correlation_and_tail(bridge):
    player, worker = bridge
    reset_obs, reset_info = worker.reset()
    assert "fast_policy" not in reset_obs[1]["realtime"]
    assert "fast_policy" not in reset_info["realtime"]
    assert "values" not in worker.fast_policy_manifest()
    source = (
        "def on_sample(sample, state):\n"
        "    last = state['last']\n"
        "    angle = sample['orbit_deg']\n"
        "    state['last'] = angle\n"
        "    if last is not None and 0 < (2 - last) % 360 <= (angle - last) % 360:\n"
        "        return 'trigger'\n"
        "    return 'wait'"
    )
    result, window = delegate(worker, source, fields=["orbit_deg"], tail=0.2)
    obs, reward, done, info = result
    receipt = info["fast_policy"]
    assert receipt["status"] == "completed"
    assert receipt["samples"] == 2
    assert receipt["sent_to_unity"] and receipt["logical_actions_delta"] == 1
    assert receipt["trigger_seq"] == player.commands[0]["observation_seq"] == 3
    assert receipt["command_seq"] == player.commands[0]["command_seq"] == 1
    assert receipt["completion_sim_time"] - receipt["applied_sim_time"] == pytest.approx(0.3)
    assert receipt["ended_sim_time"] - receipt["completion_sim_time"] >= 0.2 - 1e-7
    assert len(player.commands) == 1
    assert "fast_policy" not in obs[1]["realtime"]
    assert "fast_policy" not in info["realtime"]
    assert reward == {} and not done["__all__"] and window is None


def test_rgb_only_policy_can_trigger_without_transition_video_history(bridge):
    player, worker = bridge
    player.camera_enabled = True
    player.camera_allowed = True
    worker.reset()
    source = (
        "def on_sample(sample, state):\n"
        "    if pixel(1, 1, 0) > 150:\n"
        "        return 'trigger'\n"
        "    return 'wait'"
    )
    result, window = delegate(worker, source, cameras=[0])
    assert result[3]["fast_policy"]["status"] == "completed"
    assert window is None
    assert len(player.commands) == 1


def test_visible_camera_does_not_implicitly_grant_fast_policy_access(bridge):
    player, worker = bridge
    player.camera_enabled = True
    obs, _ = worker.reset()
    assert obs[1]["vis"][0]
    assert worker.fast_policy_manifest()["cameras"] == []
    with pytest.raises(ValueError, match="advertised camera"):
        delegate(worker, "def on_sample(sample, state):\n    return 'trigger'", cameras=[0])
    assert player.commands == []


def test_repeated_sequences_and_invalid_samples_do_not_count_toward_policy(bridge):
    player, worker = bridge
    player.invalid_at = (1, 3)
    worker.reset()
    result, _ = delegate(worker, _WAIT, fields=["orbit_deg"], wait=0.5)
    receipt = result[3]["fast_policy"]
    assert receipt["status"] == "no_trigger"
    assert receipt["samples"] == 2
    assert receipt["ended_sim_time"] == pytest.approx(0.5)
    assert not receipt["sent_to_unity"] and player.commands == []


@pytest.mark.parametrize("configured, advertised", [(False, True), (True, False)])
def test_feature_requires_both_task_opt_in_and_player_extension(bridge, configured, advertised):
    player, worker = bridge
    player.opted_in, player.extended = configured, advertised
    worker.reset()
    assert worker.fast_policy_manifest() is None
    with pytest.raises(RuntimeError, match="opted-in task"):
        delegate(worker, _TRIGGER)
    assert player.commands == []


def test_prior_ordinary_func_action_busy_and_old_epoch_cannot_dispatch(bridge):
    player, worker = bridge
    _, original = worker.reset()
    worker.reset()
    with pytest.raises(ValueError, match="stale fast policy"):
        delegate(worker, _TRIGGER, epoch=original["realtime"]["episode_epoch"])
    assert worker.step({1: _PING})[3]["realtime"]["action_applied"]
    result, _ = delegate(worker, _TRIGGER)
    assert result[3]["fast_policy"]["status"] == "rejected_busy"
    assert len(player.commands) == 1


def test_action_ack_only_reports_in_flight_when_the_window_never_closes(bridge, monkeypatch):
    player, worker = bridge
    player.freeze_after_accept = True
    monkeypatch.setattr(fast_policy, "STALL_SECONDS", 0.25)
    worker.reset()
    result, _ = delegate(worker, _TRIGGER)
    receipt = result[3]["fast_policy"]
    assert receipt["status"] == "action_in_flight"
    assert receipt["sent_to_unity"]
    assert "completion_sim_time" not in receipt
    assert len(player.commands) == 1


def test_command_close_correlates_with_the_new_action_after_an_old_completion(bridge):
    player, worker = bridge
    worker.reset()
    first, _ = delegate(worker, _TRIGGER)
    assert first[3]["fast_policy"]["status"] == "completed"

    player.close_status = "timeout"
    second, _ = delegate(worker, _TRIGGER)
    receipt = second[3]["fast_policy"]
    assert receipt["status"] == "timeout"
    assert receipt["command_seq"] == 2
    assert receipt["logical_actions_delta"] == 1
    assert receipt["completion_sim_time"] - receipt["applied_sim_time"] == pytest.approx(0.3)
    assert [command["command_seq"] for command in player.commands] == [1, 2]


def test_completed_action_status_survives_a_stalled_observation_tail(bridge, monkeypatch):
    player, worker = bridge
    player.freeze_after_close = True
    monkeypatch.setattr(fast_policy, "STALL_SECONDS", 0.25)
    worker.reset()
    result, _ = delegate(worker, _TRIGGER, tail=0.4)
    receipt = result[3]["fast_policy"]
    assert receipt["status"] == "observation_stalled" and receipt["action_status"] == "completed"
    assert receipt["sent_to_unity"] and receipt["completion_sim_time"] is not None
    assert len(player.commands) == 1


def test_observation_tail_delivers_a_terminal_and_its_rewards_once(bridge):
    player, worker = bridge
    player.shaping_at = 6
    player.terminal_at = 7
    worker.reset()
    result, _ = delegate(worker, _TRIGGER, tail=0.7)
    _, rewards, done, info = result
    receipt = info["fast_policy"]
    assert receipt["status"] == "terminal" and receipt["action_status"] == "completed"
    assert receipt["completion_sim_time"] < 0.6 < receipt["ended_sim_time"]
    assert done["__all__"] and rewards == {1: 1.0}
    assert worker.step({1: _PING})[1] == {}
    assert len(player.commands) == 1


def test_concurrent_reset_revokes_the_waiting_delegation_before_dispatch(bridge):
    player, worker = bridge
    worker.reset()
    with ThreadPoolExecutor(max_workers=1) as pool:
        prior = pool.submit(delegate, worker, _WAIT, wait=5.0)
        assert player.clock.wait(2)
        _, reset_info = worker.reset()
        with pytest.raises(fast_policy.FastPolicyInterrupted, match="interrupted by reset") as interrupted:
            prior.result(timeout=2)
    assert player.commands == []
    assert not interrupted.value.receipt["sent_to_unity"]
    assert interrupted.value.receipt["action_status"] == "not_sent"
    epoch = reset_info["realtime"]["episode_epoch"]
    result, _ = delegate(worker, _TRIGGER, epoch=epoch)
    assert result[3]["fast_policy"]["status"] == "completed"
    assert player.commands[0]["episode_epoch"] == epoch


def test_concurrent_reset_preserves_the_in_flight_command_receipt(bridge):
    player, worker = bridge
    player.freeze_after_accept = True
    _, prior_info = worker.reset()
    with ThreadPoolExecutor(max_workers=1) as pool:
        prior = pool.submit(delegate, worker, _TRIGGER)
        assert player.acceptance_published.wait(2)
        worker.reset()
        with pytest.raises(fast_policy.FastPolicyInterrupted) as interrupted:
            prior.result(timeout=2)
    receipt = interrupted.value.receipt
    assert receipt["episode_epoch"] == prior_info["realtime"]["episode_epoch"]
    assert receipt["status"] == "interrupted" and receipt["action_status"] == "unknown"
    assert receipt["sent_to_unity"] and receipt["command_seq"] == player.commands[0]["command_seq"]


def make_ark_env(worker, *, max_attempts):
    env = make_env([], max_attempts=max_attempts)
    sub = object.__new__(ArkSubEnv)
    sub.env_info_mgr = env.sub_env.env_info_mgr
    env.sub_env = sub
    env._attempt_step = 0
    sub._realtime_worker = worker
    sub.ml_unity_id_map = {1: 1}
    sub._tool_manifest_by_unity_id = {1: {"tools": [{"name": "Ping", "arguments": []}]}}

    def reset(**kwargs):
        obs, info = worker.reset()
        sub._delivered_realtime_metadata = info["realtime"]
        return obs, info

    sub.reset = reset
    reset()
    transitions = []
    env.rollout_ctx.record_transition = lambda **transition: transitions.append(transition)
    return env, transitions


def test_invalid_delegated_action_settles_background_rewards_without_dispatch(bridge):
    player, worker = bridge
    player.shaping_at = 1
    env, transitions = make_ark_env(worker, max_attempts=1)
    player.clock.set()
    with worker._snapshots_changed:
        assert worker._snapshots_changed.wait_for(lambda: worker._rewards.get(1) == 2.0, timeout=0.4)
    bad_action = '<tool_call>{"name":"Missing","arguments":{}}</tool_call>'
    _, reward, done, info = env.run_fast_policy({1: bad_action}, source="invalid rule source")
    assert info["fast_policy"]["status"] == "invalid_action"
    assert info["fast_policy"]["samples"] == 0 and not info["fast_policy"]["sent_to_unity"]
    assert not done["__all__"] and reward == {1: 2.0}
    assert transitions[0]["code_act"] == {} and player.commands == []
    _, reward, _, info = env.run_fast_policy({1: bad_action}, source=_WAIT)
    assert info["fast_policy"]["status"] == "invalid_action" and reward == {}


def test_terminal_without_delegated_action_commits_rewards_once_and_resets_attempt(bridge):
    player, worker = bridge
    player.shaping_at = 1
    player.terminal_at = 4
    env, transitions = make_ark_env(worker, max_attempts=2)

    obs, reward, done, info = env.run_fast_policy({1: _PING}, source=_WAIT, fields=["orbit_deg"])

    assert reward == {1: 1.0}
    assert not done["__all__"] and info["attempt"]["auto_reset"]
    assert not info["attempt"]["success"]
    assert info["fast_policy"]["status"] == "terminal" and not info["fast_policy"]["sent_to_unity"]
    assert obs[1]["realtime"]["episode_epoch"] == "session-2"
    assert transitions[0]["next_obs"][1]["realtime"]["episode_epoch"] == "session-1"
    assert transitions[0]["reward"] == {1: 1.0} and transitions[0]["code_act"] == {}

    player.shaping_at = None
    _, reward, done, info = env.run_fast_policy({1: _PING}, source=_WAIT, fields=["orbit_deg"])
    assert reward == {1: -1.0} and done["__all__"]
    assert info["rollout"]["truncated"]
    assert len(transitions) == 2 and player.commands == []
