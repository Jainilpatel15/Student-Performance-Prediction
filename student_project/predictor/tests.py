from django.contrib.auth.models import User
from django.test import Client, TestCase
from django.urls import reverse

from .models import StudentRecord


class PredictorViewTests(TestCase):
	def setUp(self):
		self.username = 'testuser'
		self.password = 'testpass123'
		User.objects.create_user(
			username=self.username,
			email='test@example.com',
			password=self.password,
		)

	def _payload(self):
		return {
			'source_form': 'performance',
			'name': 'Aarav',
			'student_id': 'STU-1001',
			'gender': 'male',
			'age': '16',
			'study_level': 'school',
			'course': 'Class 10',
			'study_hours': '6',
			'attendance': '88',
			'previous_marks': '74',
			'sleep_hours': '7',
			'internet_usage': '2',
			'participation': '1',
		}

	def test_login_page_loads(self):
		response = self.client.get(reverse('login'))
		self.assertEqual(response.status_code, 200)

	def test_home_requires_authentication(self):
		unauthenticated_client = Client()
		response = unauthenticated_client.get(reverse('home'))
		self.assertEqual(response.status_code, 302)
		self.assertTrue(response.url.startswith(reverse('login')))

	def test_predict_view_returns_result(self):
		logged_in = self.client.login(username=self.username, password=self.password)
		self.assertTrue(logged_in)

		response = self.client.post(reverse('predict'), self._payload())

		self.assertEqual(response.status_code, 200)
		self.assertContains(response, 'Predicted Overall Score')

	def test_predict_view_saves_student_record(self):
		self.client.login(username=self.username, password=self.password)

		self.client.post(reverse('predict'), self._payload())

		self.assertEqual(StudentRecord.objects.count(), 1)
		record = StudentRecord.objects.first()
		self.assertEqual(record.name, 'Aarav')
		self.assertEqual(record.student_id, 'STU-1001')
		self.assertIn('Predicted Overall Score', record.predicted_result)

	def test_records_page_lists_saved_data(self):
		self.client.login(username=self.username, password=self.password)
		self.client.post(reverse('predict'), self._payload())

		response = self.client.get(reverse('records'))

		self.assertEqual(response.status_code, 200)
		self.assertContains(response, 'Records Overview')
		self.assertContains(response, 'Aarav')
		self.assertContains(response, 'STU-1001')
