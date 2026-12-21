import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from agent_ark.ark_env.ark_env import ArkEnv  # noqa: E402
from agent_ark.ark_env.ark_sub_env import ArkSubEnv  # noqa: E402
from agent_ark.ark_env.direct_env import MAX_GROUP_SEED, EnvInfoManager, EnvWrapper  # noqa: E402


class QualifiedTaskSeedTest(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.mods = Path(workspace.name)
        self.cfg = {'mod_path': str(self.mods)}
        self.baseline = {
            'override_by_task': True,
            'load_mod_mode': 'task_name',
            'action_mode': 'func',
            'engine_para': {},
            'max_attempts': 1,
            'max_steps_per_attempt': 4,
            'reroll_group_seed_on_same_task': False,
        }
        for name in ('config.yaml', 'config.yaml.bak'):
            (self.mods / name).write_text(yaml.safe_dump(self.baseline), encoding='utf-8')
        (self.mods / 'config.json').write_text(json.dumps(self.baseline), encoding='utf-8')

    def add_task(self, name, task_config, *, use_json=False):
        root = self.mods / 'all_tasks' / name
        (root / 'cfg').mkdir(parents=True, exist_ok=True)
        (root / 'catalog.json').write_text('{}', encoding='utf-8')
        suffix, dump = ('json', json.dumps) if use_json else ('yaml', yaml.safe_dump)
        (root / 'cfg' / f'task_config.{suffix}').write_text(dump(task_config), encoding='utf-8')

    def root_configs(self):
        return tuple((self.mods / name).read_bytes() for name in ('config.yaml', 'config.json', 'config.yaml.bak'))

    def fake_player(self):
        prepare = patch.object(ArkSubEnv, '_prepare_unity_for_reset')
        reset = patch.object(
            ArkSubEnv,
            '_reset_started_unity_episode',
            return_value=({0: {'step_msg': 'decision'}}, {}),
        )
        self.start_player = prepare.start()
        self.addCleanup(prepare.stop)
        reset.start()
        self.addCleanup(reset.stop)
        env = ArkEnv(self.cfg)
        env.sub_env.ml_unity_id_map = {0: 0}
        return env

    def test_installed_config_controls_omitted_and_explicit_seeds(self):
        self.add_task('qualified', {'qualified_canonical_seeds': [198, MAX_GROUP_SEED]})
        manager = EnvInfoManager(self.cfg)
        baseline = (self.mods / 'config.yaml.bak').read_bytes()
        with patch('agent_ark.ark_env.direct_env.random.choice', return_value=198) as choose:
            manager.reset(task_name='qualified')
            self.assertEqual(manager.env_config['group_seed'], 198)
            manager.reset(task_name='qualified')
            self.assertEqual(manager.env_config['group_seed'], 198)
            choose.assert_called_once_with((198, MAX_GROUP_SEED))

        manager.reset(task_name='qualified', group_seed=MAX_GROUP_SEED)
        yaml_config = yaml.safe_load((self.mods / 'config.yaml').read_bytes())
        json_config = json.loads((self.mods / 'config.json').read_bytes())
        self.assertEqual(yaml_config, json_config)
        self.assertEqual(json_config['group_seed'], MAX_GROUP_SEED)
        self.assertEqual((self.mods / 'config.yaml.bak').read_bytes(), baseline)
        payload = EnvWrapper._build_unity_env_params_payload(manager.env_config)
        self.assertEqual(payload['group_seed'], MAX_GROUP_SEED)
        self.assertNotIn('qualified_canonical_seeds', payload)

    def test_json_fallback_and_switching_to_an_ordinary_task(self):
        self.add_task('qualified', {'qualified_canonical_seeds': [799]}, use_json=True)
        self.add_task('ordinary', {})
        manager = EnvInfoManager(self.cfg)
        manager.reset(task_name='qualified')
        self.assertEqual(manager.env_config['group_seed'], 799)
        with patch('agent_ark.ark_env.direct_env.random.randint', return_value=18) as choose:
            manager.reset(task_name='ordinary')
            self.assertEqual(manager.env_config['group_seed'], 18)
            choose.assert_called_once_with(1, MAX_GROUP_SEED)
        manager.reset(task_name='ordinary', group_seed=0)
        self.assertEqual(manager.env_config['group_seed'], 0)
        manager.reset(task_name='qualified')
        self.assertEqual(manager.env_config['group_seed'], 799)

    def test_malformed_declarations_fail_before_writing_effective_config(self):
        manager = EnvInfoManager(self.cfg)
        baseline = self.root_configs()
        for invalid in (None, [], '7', [7, 7], [True], ['7'], [7.0], [0], [MAX_GROUP_SEED + 1]):
            with self.subTest(declaration=invalid):
                self.add_task('qualified', {'qualified_canonical_seeds': invalid})
                with self.assertRaisesRegex(ValueError, r"Task 'qualified'.*qualified_canonical_seeds"):
                    manager.reset(task_name='qualified')
                self.assertEqual(self.root_configs(), baseline)

    def test_invalid_seed_does_not_start_player_or_disturb_running_rollout(self):
        self.add_task('qualified', {'qualified_canonical_seeds': [1, 409]})
        env = self.fake_player()
        baseline = self.root_configs()
        with self.assertRaisesRegex(ValueError, r"Task 'qualified'.*group_seed=2.*1, 409"):
            env.reset(task_name='qualified', group_seed=2)
        self.start_player.assert_not_called()
        self.assertIsNone(env.sub_env.env)
        self.assertEqual(self.root_configs(), baseline)

        _, info = env.reset(task_name='qualified')
        self.assertIn(info['rollout']['group_seed'], (1, 409))
        _, info = env.reset(task_name='qualified', group_seed=409)
        self.assertEqual(info['attempt']['group_seed'], 409)
        self.assertEqual(info['rollout']['group_seed'], 409)
        baseline = self.root_configs()
        manager = env.sub_env.env_info_mgr
        effective, selection = manager.env_config, manager.now_task_info
        env._transition_frames = {0: {'step': 2}}
        env.sub_env._transition_frames = {0: {0: (b'frame',)}}
        env._attempt_step = 2
        env._realtime_observation_epoch = 7
        env._attempt_initial_image_records = [{'placeholder': True}]
        self.start_player.reset_mock()

        for invalid in (1.2, True, 0, 2):
            with self.subTest(group_seed=invalid):
                with self.assertRaisesRegex(ValueError, r"Task 'qualified'.*Valid group_seed values: 1, 409"):
                    env.reset(task_name='qualified', group_seed=invalid)
        self.start_player.assert_not_called()
        self.assertEqual(self.root_configs(), baseline)
        self.assertIs(manager.env_config, effective)
        self.assertIs(manager.now_task_info, selection)
        self.assertEqual(env._transition_frames, {0: {'step': 2}})
        self.assertEqual(env.sub_env._transition_frames, {0: {0: (b'frame',)}})
        self.assertEqual(env._attempt_step, 2)
        self.assertEqual(env._realtime_observation_epoch, 7)
        self.assertEqual(env._attempt_initial_image_records, [{'placeholder': True}])
        _, info = env.reset(task_name='qualified')
        self.assertEqual(info['rollout']['group_seed'], 409)

    def test_attempt_reroll_and_replay_select_only_qualified_seeds(self):
        self.add_task('qualified', {
            'qualified_canonical_seeds': [14, 81, 818],
            'max_attempts': 4,
            'reroll_group_seed_on_same_task': True,
        })
        self.add_task('ordinary', {'max_attempts': 4, 'reroll_group_seed_on_same_task': True})
        env = self.fake_player()
        root_seed = 81
        env.reset(task_name='qualified', group_seed=root_seed)
        with patch.object(ArkSubEnv, 'step', return_value=(
            {0: {'step_msg': 'attempt completed'}},
            {0: 1.0},
            {0: True, '__all__': True},
            {},
        )):
            _, _, done, info = env.step({0: 'action'})
        self.assertFalse(done['__all__'])
        self.assertTrue(info['attempt']['auto_reset'])
        second_seed = info['attempt']['next_attempt_group_seed']
        self.assertIn(second_seed, (14, 81, 818))

        _, info = env.reset(task_name='qualified', group_seed=root_seed, start_attempt_index=4)
        first_history = info['rollout']['attempt_group_seed_history']
        self.assertEqual(len(first_history), 4)
        self.assertEqual(first_history[:2], [root_seed, second_seed])
        self.assertEqual(info['rollout']['group_seed'], root_seed)
        self.assertEqual(info['attempt']['group_seed'], first_history[-1])
        self.assertLessEqual(set(first_history), {14, 81, 818})
        _, info = env.reset(task_name='qualified', group_seed=root_seed, start_attempt_index=4)
        self.assertEqual(info['rollout']['attempt_group_seed_history'], first_history)

        _, info = env.reset(task_name='ordinary', group_seed=root_seed, start_attempt_index=4)
        legacy_digest = hashlib.sha256(f'{root_seed}::ordinary::4'.encode()).digest()
        legacy_seed = int.from_bytes(legacy_digest[:8], 'big') % MAX_GROUP_SEED + 1
        self.assertEqual(info['attempt']['group_seed'], legacy_seed)


if __name__ == '__main__':
    unittest.main()
