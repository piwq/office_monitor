from django.test import TestCase, Client
from django.urls import reverse
from django.contrib.auth.models import User
from .models import Employee, Camera, DetectionLog


class EmployeeModelTest(TestCase):
    def setUp(self):
        self.emp = Employee.all_objects.create(
            first_name='Иван', last_name='Иванов', position='Разработчик'
        )

    def test_active_manager_shows_only_active(self):
        """ActiveEmployeeManager возвращает только активных"""
        self.assertEqual(Employee.objects.count(), 1)
        self.emp.is_active = False
        self.emp.save()
        self.assertEqual(Employee.objects.count(), 0)

    def test_all_objects_shows_all(self):
        """all_objects возвращает всех, включая уволенных"""
        self.emp.is_active = False
        self.emp.save()
        self.assertEqual(Employee.all_objects.count(), 1)

    def test_soft_delete(self):
        """fire_employee делает soft delete, а не физическое удаление"""
        user = User.objects.create_user('admin', password='admin123')
        self.client.login(username='admin', password='admin123')
        url = reverse('fire_employee', args=[self.emp.pk])
        response = self.client.post(url)
        self.assertEqual(response.status_code, 200)
        self.emp.refresh_from_db()
        self.assertFalse(self.emp.is_active)
        self.assertTrue(Employee.all_objects.filter(pk=self.emp.pk).exists())


class DetectionAPITest(TestCase):
    def setUp(self):
        self.employee = Employee.all_objects.create(
            first_name='Тест', last_name='Тестов', position='QA'
        )
        self.camera = Camera.objects.create(name='Камера 1', is_active=True)
        self.url = reverse('api_detect')

    def test_valid_detection_creates_log(self):
        """Валидный запрос создаёт DetectionLog"""
        data = {'employee_id': self.employee.id, 'camera_id': self.camera.id, 'confidence': 97.5}
        response = self.client.post(self.url, data, content_type='application/json')
        self.assertEqual(response.status_code, 201)
        self.assertEqual(DetectionLog.objects.count(), 1)

    def test_invalid_confidence_rejected(self):
        """confidence > 100 отклоняется с 400"""
        data = {'employee_id': self.employee.id, 'camera_id': self.camera.id, 'confidence': 999}
        response = self.client.post(self.url, data, content_type='application/json')
        self.assertEqual(response.status_code, 400)

    def test_missing_fields_rejected(self):
        """Запрос без обязательных полей возвращает 400"""
        response = self.client.post(self.url, {}, content_type='application/json')
        self.assertEqual(response.status_code, 400)

    def test_nonexistent_employee_returns_404(self):
        """Несуществующий сотрудник — 404"""
        data = {'employee_id': 9999, 'camera_id': self.camera.id, 'confidence': 95.0}
        response = self.client.post(self.url, data, content_type='application/json')
        self.assertEqual(response.status_code, 404)

    def test_throttling_prevents_duplicate_log(self):
        """Повторная детекция в течение минуты не записывается дважды"""
        data = {'employee_id': self.employee.id, 'camera_id': self.camera.id, 'confidence': 95.0}
        self.client.post(self.url, data, content_type='application/json')
        self.client.post(self.url, data, content_type='application/json')
        self.assertEqual(DetectionLog.objects.count(), 1)


class AuthTest(TestCase):
    def test_dashboard_redirects_anonymous(self):
        """Анонимный пользователь перенаправляется на логин"""
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 302)
        self.assertIn('/accounts/login/', response['Location'])

    def test_dashboard_accessible_after_login(self):
        """Залогиненный пользователь видит дашборд"""
        User.objects.create_user('admin', password='admin123')
        self.client.login(username='admin', password='admin123')
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
