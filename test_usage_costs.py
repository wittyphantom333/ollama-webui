import importlib
import os
import unittest
from datetime import datetime
from unittest.mock import patch

TABLE = {
    'deepseek-v4.1-flash': {
        'input': 0.30, 'cached_input': 0.006, 'output': 1.20,
        'off_peak': {'input': 0.15, 'cached_input': 0.003, 'output': 0.60},
    },
    'gpt-oss:20b': {'input': 0.07, 'cached_input': 0.035, 'output': 0.30},
}
# In the past: usage pages only show records up to now.
PEAK = datetime(2026, 12, 22, 13, 0)      # Tuesday 13:00 UTC
OFF_PEAK = datetime(2026, 12, 26, 13, 0)  # Saturday


class PricingUnitTests(unittest.TestCase):
    def setUp(self):
        self.pricing = importlib.import_module('pricing')

    def test_rates(self):
        p = self.pricing
        self.assertEqual(p.rates_for(TABLE, 'qwen3.8:27b', False), {'input': 0.0, 'output': 0.0})
        self.assertEqual(p.rates_for(TABLE, 'colibri/qwen3.8-27b-colibri', False), {'input': 0.0, 'output': 0.0})
        self.assertEqual(p.rates_for(TABLE, 'deepseek-v4.1-flash:cloud', False), {'input': 0.30, 'output': 1.20})
        self.assertEqual(p.rates_for(TABLE, 'deepseek-v4.1-flash:cloud', True), {'input': 0.15, 'output': 0.60})
        self.assertEqual(p.rates_for(TABLE, 'gpt-oss:20b-cloud', True), {'input': 0.07, 'output': 0.30})
        self.assertIsNone(p.rates_for(TABLE, 'qwen3-coder-next:cloud', False))

    def test_off_peak_window(self):
        p = self.pricing
        self.assertFalse(p.is_off_peak(datetime(2026, 12, 29, 12, 0)))
        self.assertFalse(p.is_off_peak(datetime(2026, 12, 29, 17, 59)))
        self.assertTrue(p.is_off_peak(datetime(2026, 12, 29, 18, 0)))
        self.assertTrue(p.is_off_peak(datetime(2026, 12, 29, 11, 59)))
        self.assertTrue(p.is_off_peak(OFF_PEAK))


class UsageCostPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = patch.dict(os.environ, {
            'DATABASE_URL': 'sqlite://', 'SECRET_KEY': 'usage-cost-test-only', 'COLIBRI_ENABLED': '0',
        })
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.portal = importlib.import_module('app')
        if cls.portal.app.config['SQLALCHEMY_DATABASE_URI'] != 'sqlite://':
            raise RuntimeError('Run in a fresh process with an isolated in-memory database')
        cls.portal.app.config['TESTING'] = True
        cls.portal.app.config['WTF_CSRF_ENABLED'] = False
        cls.price_patch = patch('pricing.get_price_table', return_value=TABLE)
        cls.price_patch.start()
        cls.addClassCleanup(cls.price_patch.stop)
        from models import Group, UsageRecord, User, db
        with cls.portal.app.app_context():
            db.create_all()
            group = Group(name='uc-pro', agent_models={}, feature_flags={})
            db.session.add(group)
            db.session.commit()
            admin = User(username='uc-admin', email='uc-admin@example.invalid', password_hash='unused', is_admin=True, group_id=group.id)
            db.session.add(admin)
            db.session.commit()
            rows = [
                ('deepseek-v4.1-flash:cloud', 1_000_000, 100_000, PEAK),      # $0.42
                ('deepseek-v4.1-flash:cloud', 1_000_000, 100_000, OFF_PEAK),  # $0.21
                ('qwen3.8:27b', 500_000, 50_000, PEAK),                        # local, $0
                ('qwen3-coder-next:cloud', 10_000, 1_000, PEAK),               # unpriced
            ]
            for model, prompt, completion, at in rows:
                db.session.add(UsageRecord(user_id=admin.id, model=model, tier='default',
                                           prompt_tokens=prompt, completion_tokens=completion,
                                           total_tokens=prompt + completion, created_at=at))
            db.session.commit()
            cls.admin_id = admin.id
            cls.first_record = UsageRecord.query.order_by(UsageRecord.id).first().id

    @classmethod
    def tearDownClass(cls):
        with cls.portal.app.app_context():
            from models import db
            db.session.remove()

    def setUp(self):
        self.client = self.portal.app.test_client()
        with self.client.session_transaction() as session:
            session['_user_id'] = str(self.admin_id)
            session['_fresh'] = True

    def test_sql_off_peak_matches_python(self):
        from sqlalchemy import select
        from models import db
        from pricing import is_off_peak, off_peak_sql
        from models import UsageRecord
        with self.portal.app.app_context():
            for at in (datetime(2026, 12, 22, 11, 59), datetime(2026, 12, 22, 12, 0), datetime(2026, 12, 22, 17, 59),
                       datetime(2026, 12, 22, 18, 0), OFF_PEAK, datetime(2026, 12, 27, 15, 0)):
                rec = UsageRecord(user_id=self.admin_id, model='x', tier='default', created_at=at)
                db.session.add(rec)
                db.session.flush()
                sql = db.session.execute(select(off_peak_sql(UsageRecord.created_at)).where(UsageRecord.id == rec.id)).scalar()
                self.assertEqual(bool(sql), is_off_peak(at), at)
            db.session.rollback()

    def test_usage_page_costs(self):
        html = self.client.get('/usage?preset=all').get_data(as_text=True)
        self.assertIn('Est. Cost', html)
        self.assertIn('$0.63', html)                         # total, local free, unpriced excluded
        self.assertIn('Cost by Group', html)
        self.assertIn('uc-pro', html)
        self.assertIn('Cost by Model', html)
        self.assertIn('Excludes 1 request on models without a published price: qwen3-coder-next:cloud', html)

    def test_user_page_costs(self):
        html = self.client.get(f'/usage/user/{self.admin_id}?preset=all').get_data(as_text=True)
        self.assertIn('$0.63', html)
        self.assertIn('$0.42', html)                         # peak request row
        self.assertIn('$0.21', html)                         # off-peak request row

    def test_request_detail_cost(self):
        data = self.client.get(f'/request/{self.first_record}').get_json()
        self.assertAlmostEqual(data['cost_usd'], 0.42)


if __name__ == '__main__':
    unittest.main()
