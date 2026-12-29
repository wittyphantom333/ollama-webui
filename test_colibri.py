import importlib
import json
import os
import unittest
from unittest.mock import Mock, patch


class ColibriTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = patch.dict(os.environ, {
            'DATABASE_URL': 'sqlite://', 'SECRET_KEY': 'colibri-test-only',
            'COLIBRI_ENABLED': '0',
        })
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.portal = importlib.import_module('app')
        if cls.portal.app.config['SQLALCHEMY_DATABASE_URI'] != 'sqlite://':
            raise RuntimeError('Run Colibri tests in a fresh process with an isolated in-memory database')
        cls.portal.app.config['TESTING'] = True
        cls.portal.app.config['WTF_CSRF_ENABLED'] = False
        from models import User, db
        with cls.portal.app.app_context():
            user = User(username='colibri-test', email='colibri@example.invalid', password_hash='unused', is_admin=True)
            db.session.add(user)
            db.session.commit()
            cls.user_id = user.id

    @classmethod
    def tearDownClass(cls):
        with cls.portal.app.app_context():
            from models import db
            db.session.remove()
            db.drop_all()

    def setUp(self):
        self.client = self.portal.app.test_client()
        with self.client.session_transaction() as session:
            session['_user_id'] = str(self.user_id)
            session['_fresh'] = True
        self.enabled = patch.object(self.portal, 'COLIBRI_ENABLED', True)
        self.enabled.start()
        self.portal._colibri_cache = None
        self.portal._colibri_cache_until = 0
        self.addCleanup(self.enabled.stop)

    @staticmethod
    def response(payload):
        response = Mock()
        response.status_code = 200
        response.ok = True
        response.json.return_value = payload
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        return response

    def catalog(self):
        return {'enabled': True, 'models': [{
            'name': 'colibri/test-model', 'label': 'Colibri (experimental) - test-model',
            'backend': 'colibri', 'context_length': 32768,
        }], 'error': None}

    def test_disabled_backend_makes_no_network_calls(self):
        with patch.object(self.portal, 'COLIBRI_ENABLED', False), patch.object(self.portal.requests, 'get') as get:
            self.assertFalse(self.portal.colibri_catalog()['enabled'])
            get.assert_not_called()
            response = self.client.post('/api/chat', json={'model': 'colibri/test-model', 'message': 'hello'})
            self.assertEqual(response.status_code, 503)

    def test_discovery_uses_context_and_is_cached(self):
        response = self.response({'data': [{'id': 'test-model', 'context_length': 32768, 'capabilities': ['chat']}]})
        with patch.object(self.portal.requests, 'get', return_value=response) as get:
            first = self.portal.colibri_catalog()
            self.assertEqual(first, self.catalog())
            self.assertEqual(self.portal.colibri_catalog(), first)
            get.assert_called_once()

    def test_invalid_discovery_is_visible(self):
        with patch.object(self.portal.requests, 'get', return_value=self.response({'data': [{'id': 'missing-context'}]})):
            result = self.portal.colibri_catalog()
            self.assertEqual(result['models'], [])
            self.assertIn('context_length', result['error'])

    def test_chat_selector_and_read_only_models_survive_ollama_outage(self):
        with patch.object(self.portal, 'cached_ollama', return_value=None), patch.object(self.portal, 'colibri_catalog', return_value=self.catalog()):
            chat = self.client.get('/chat?model=colibri/test-model')
            self.assertEqual(chat.status_code, 200)
            self.assertIn(b'id="backend-select"', chat.data)
            self.assertIn(b'data-backend="colibri"', chat.data)
            models = self.client.get('/models')
            self.assertEqual(models.status_code, 200)
            self.assertIn(b'colibri/test-model', models.data)
            self.assertNotIn(b'/models/delete/colibri', models.data)
            self.assertNotIn(b'/models/load/colibri', models.data)

    def test_native_chat_does_not_send_ollama_options(self):
        response = self.response({'type': 'message', 'content': [{'type': 'text', 'text': 'hello back'}]})
        with patch.object(self.portal, 'colibri_catalog', return_value=self.catalog()), patch.object(self.portal.requests, 'post', return_value=response) as post:
            result = self.client.post('/api/chat', json={
                'model': 'colibri/test-model', 'message': 'hello',
                'conversation': [{'role': 'user', 'content': 'earlier'}],
            })
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json['response'], 'hello back')
            body = post.call_args.kwargs['json']
            self.assertEqual(body['model'], 'test-model')
            self.assertNotIn('keep_alive', body)
            self.assertEqual(len(body['messages']), 2)
            response.__exit__.assert_called_once()

    def test_streaming_is_translated_to_existing_browser_contract(self):
        upstream = self.response(None)
        upstream.headers = {'Content-Type': 'text/event-stream'}
        events = [
            {'type': 'ping'},
            {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': 'hello'}},
            {'type': 'message_stop'},
        ]
        upstream.iter_lines.return_value = iter(line for event in events for line in ['event: ' + event['type'], 'data: ' + json.dumps(event), ''])
        with patch.object(self.portal, 'colibri_catalog', return_value=self.catalog()), patch.object(self.portal.requests, 'post', return_value=upstream):
            result = self.client.post('/api/chat', json={'model': 'colibri/test-model', 'message': 'hi', 'stream': True})
            output = result.data.decode()
            self.assertIn(': ping\n\n', output)
            events = [json.loads(part[6:]) for part in output.strip().split('\n\n') if part.startswith('data:')]
            self.assertEqual(events[0], {'delta': 'hello', 'content': 'hello'})
            self.assertTrue(events[-1]['done'])
            self.assertEqual(events[-1]['conversation'][-1]['content'], 'hello')
            upstream.__exit__.assert_called_once()

    def test_truncated_stream_reports_error_not_done(self):
        upstream = self.response(None)
        upstream.headers = {'Content-Type': 'text/event-stream'}
        upstream.iter_lines.return_value = iter([])
        with patch.object(self.portal, 'colibri_catalog', return_value=self.catalog()), patch.object(self.portal.requests, 'post', return_value=upstream):
            response = self.client.post('/api/chat', json={'model': 'colibri/test-model', 'message': 'hi', 'stream': True})
            self.assertIn(b'without message_stop', response.data)
            self.assertNotIn(b'"done": true', response.data)

    def test_unknown_colibri_model_never_hits_ollama(self):
        with patch.object(self.portal, 'colibri_catalog', return_value=self.catalog()), patch.object(self.portal.requests, 'post') as post:
            response = self.client.post('/api/chat', json={'model': 'colibri/unknown', 'message': 'hi'})
            self.assertEqual(response.status_code, 404)
            post.assert_not_called()

    def test_ollama_chat_keeps_its_existing_wire_format(self):
        with patch.object(self.portal.requests, 'post', return_value=self.response({'message': {'content': 'ollama'}})) as post:
            result = self.client.post('/api/chat', json={'model': 'ollama-test', 'message': 'hi'})
            self.assertEqual(result.json['response'], 'ollama')
            self.assertTrue(post.call_args.args[0].endswith('/api/chat'))
            self.assertEqual(post.call_args.kwargs['json']['keep_alive'], -1)

    def test_colibri_does_not_bypass_portal_login(self):
        response = self.portal.app.test_client().post('/api/chat', json={'model': 'colibri/test-model', 'message': 'hi'})
        self.assertEqual(response.status_code, 302)


if __name__ == '__main__':
    unittest.main()
