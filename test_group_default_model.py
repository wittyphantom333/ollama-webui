import importlib
import os
import unittest
from unittest.mock import patch


class GroupDefaultModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = patch.dict(os.environ, {
            'DATABASE_URL': 'sqlite://', 'SECRET_KEY': 'group-default-model-test-only',
            'COLIBRI_ENABLED': '0',
        })
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.portal = importlib.import_module('app')
        if cls.portal.app.config['SQLALCHEMY_DATABASE_URI'] != 'sqlite://':
            raise RuntimeError('Run in a fresh process with an isolated in-memory database')
        cls.portal.app.config['TESTING'] = True
        cls.portal.app.config['WTF_CSRF_ENABLED'] = False
        cls.api = importlib.import_module('api_routes')
        from models import Group, User, db
        with cls.portal.app.app_context():
            # Another test class in the same process may have dropped the
            # shared in-memory schema in its teardown.
            db.create_all()
            admin = User(username='gdm-admin', email='gdm-admin@example.invalid', password_hash='unused', is_admin=True)
            group = Group(name='gdm-pro', agent_models={'Explore': 'gemma4:cloud'}, feature_flags={})
            db.session.add_all([admin, group])
            db.session.commit()
            member = User(username='gdm-member', email='gdm-member@example.invalid', password_hash='unused', group_id=group.id)
            db.session.add(member)
            db.session.commit()
            cls.admin_id, cls.group_id, cls.member_id = admin.id, group.id, member.id

    @classmethod
    def tearDownClass(cls):
        # No drop_all: the in-memory database dies with the process, and
        # dropping it would break test classes that run after this one.
        with cls.portal.app.app_context():
            from models import db
            db.session.remove()

    def setUp(self):
        # Never reach a real Ollama/proxy from tests.
        for target, value in (('_available_model_names', ['qwen4:35b-a3b-q4_K_M', 'gemma4:cloud']),
                              ('_cloud_catalog_model_ids', ['gemma4:cloud', 'kimi-k2.7-code:cloud'])):
            p = patch.object(self.api, target, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.pulls = []
        pull = patch.object(self.api, '_pull_missing_cloud_models',
                            side_effect=lambda models: (self.pulls.append(sorted(m for m in models if m)) or ([], [])))
        pull.start()
        self.addCleanup(pull.stop)
        self.client = self.portal.app.test_client()
        with self.client.session_transaction() as session:
            session['_user_id'] = str(self.admin_id)
            session['_fresh'] = True

    def save(self, default_model):
        return self.client.post(f'/admin/groups/{self.group_id}/update', data={
            'name': 'gdm-pro', 'agent__Explore': 'gemma4:cloud', 'default_model': default_model,
        })

    def flags(self, user_id):
        from models import User, db
        with self.portal.app.app_context():
            return self.api._merged_feature_flags(db.session.get(User, user_id))

    def test_set_clear_and_reject(self):
        self.save('  qwen4:35b-a3b-q4_K_M  ')
        flags = self.flags(self.member_id)
        self.assertEqual(flags['vivus_default_model'], 'qwen4:35b-a3b-q4_K_M')
        self.assertEqual(flags['vivus_agent_models'], {'Explore': 'gemma4:cloud'})

        self.save('inherit')
        self.assertEqual(self.flags(self.member_id)['vivus_default_model'], 'qwen4:35b-a3b-q4_K_M')

        self.save('')
        self.assertNotIn('vivus_default_model', self.flags(self.member_id))

    def test_user_flag_overrides_group_default(self):
        from models import User, db
        self.save('qwen4:35b-a3b-q4_K_M')
        with self.portal.app.app_context():
            member = db.session.get(User, self.member_id)
            member.feature_flags = {'vivus_default_model': 'deepseek-v4.1-flash:cloud'}
            db.session.commit()
        try:
            self.assertEqual(self.flags(self.member_id)['vivus_default_model'], 'deepseek-v4.1-flash:cloud')
        finally:
            with self.portal.app.app_context():
                member = db.session.get(User, self.member_id)
                member.feature_flags = {}
                db.session.commit()

    def test_pages_show_default_model(self):
        self.save('qwen4:35b-a3b-q4_K_M')
        edit = self.client.get(f'/admin/groups/{self.group_id}/edit').get_data(as_text=True)
        self.assertIn('<select name="default_model"', edit)
        self.assertIn('<option value="qwen4:35b-a3b-q4_K_M" selected>', edit)
        listing = self.client.get('/admin/groups').get_data(as_text=True)
        self.assertIn('<code>qwen4:35b-a3b-q4_K_M</code>', listing)

    def test_dropdowns_list_installed_and_cloud_models(self):
        edit = self.client.get(f'/admin/groups/{self.group_id}/edit').get_data(as_text=True)
        explore = edit[edit.index('name="agent__Explore"'):]
        explore = explore[:explore.index('</select>')]
        self.assertIn('<optgroup label="Installed on this box">', explore)
        self.assertIn('<option value="gemma4:cloud" selected>', explore)
        self.assertIn('<optgroup label="Ollama Cloud — added when you save">', explore)
        self.assertIn('<option value="kimi-k2.7-code:cloud">', explore)
        self.assertIn('<option value="inherit">', explore)
        self.assertNotIn('<option value="gemma4:cloud">', explore[explore.index('Ollama Cloud'):])

    def test_save_pulls_selected_models(self):
        self.client.post(f'/admin/groups/{self.group_id}/update', data={
            'name': 'gdm-pro', 'agent__Explore': 'gemma4:cloud', 'agent__reviewer': 'kimi-k2.7-code:cloud',
            'default_model': 'qwen4:35b-a3b-q4_K_M',
        })
        self.assertEqual(self.pulls[-1], ['gemma4:cloud', 'kimi-k2.7-code:cloud', 'qwen4:35b-a3b-q4_K_M'])


class PullMissingCloudModelsTests(unittest.TestCase):
    def test_pulls_only_missing_cloud_models(self):
        api = importlib.import_module('api_routes')
        calls = []

        class Resp:
            def __init__(self, ok): self.ok, self.status_code, self.content = ok, 200 if ok else 500, b'x'
            def json(self): return {'status': 'success'} if self.ok else {'error': 'file does not exist'}

        def fake_post(url, json=None, **_):
            calls.append(json['model'])
            return Resp(json['model'] != 'nope:cloud')

        with patch.object(api, '_available_model_names', return_value=['gemma4:cloud']), \
                patch('requests.post', side_effect=fake_post):
            pulled, failed = api._pull_missing_cloud_models(
                ['gemma4:cloud', 'kimi-k2.7-code:cloud', 'qwen4:35b-a3b-q4_K_M', 'nope:cloud', '', 'inherit'])
        self.assertEqual(sorted(calls), ['kimi-k2.7-code:cloud', 'nope:cloud'])
        self.assertEqual(pulled, ['kimi-k2.7-code:cloud'])
        self.assertEqual([m for m, _ in failed], ['nope:cloud'])


if __name__ == '__main__':
    unittest.main()
