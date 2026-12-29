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
        with patch.object(self.api, '_available_model_names', return_value=['qwen4:35b-a3b-q4_K_M']), \
                patch.object(self.api, '_cloud_model_names', return_value=[]):
            edit = self.client.get(f'/admin/groups/{self.group_id}/edit').get_data(as_text=True)
        self.assertIn('name="default_model"', edit)
        self.assertIn('value="qwen4:35b-a3b-q4_K_M"', edit)
        listing = self.client.get('/admin/groups').get_data(as_text=True)
        self.assertIn('<code>qwen4:35b-a3b-q4_K_M</code>', listing)


if __name__ == '__main__':
    unittest.main()
