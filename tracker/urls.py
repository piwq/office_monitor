from django.urls import path
from .views import (
    ReceiveDetectionAPIView, dashboard, get_latest_logs,
    employee_list, fire_employee, restore_employee, add_employee,
    event_logs, employee_profile, edit_employee, camera_list,
    delete_employee_photo, capture_employee_photo, delete_detection_log,
    camera_stream_view, camera_status_api,
    set_primary_employee_photo, reassign_detection_log, detection_log_detail,
)

urlpatterns = [
    # Дашборд и API
    path('', dashboard, name='dashboard'),
    path('logs/latest/', get_latest_logs, name='get_latest_logs'),
    path('api/detect/', ReceiveDetectionAPIView.as_view(), name='api_detect'),

    # Сотрудники
    path('employees/', employee_list, name='employee_list'),
    path('employees/add/', add_employee, name='add_employee'),
    path('employees/<int:pk>/', employee_profile, name='employee_profile'),
    path('employees/<int:pk>/edit/', edit_employee, name='edit_employee'),
    path('employees/<int:pk>/fire/', fire_employee, name='fire_employee'),
    path('employees/<int:pk>/restore/', restore_employee, name='restore_employee'),
    path('employees/<int:pk>/photos/<int:photo_pk>/delete/', delete_employee_photo, name='delete_employee_photo'),
    path('employees/<int:pk>/photos/<int:photo_pk>/set-primary/', set_primary_employee_photo, name='set_primary_employee_photo'),
    path('employees/<int:pk>/photos/capture/', capture_employee_photo, name='capture_employee_photo'),

    # Журнал событий и камеры
    path('logs/', event_logs, name='event_logs'),
    path('logs/<int:pk>/', detection_log_detail, name='detection_log_detail'),
    path('logs/<int:pk>/delete/', delete_detection_log, name='delete_detection_log'),
    path('logs/<int:pk>/reassign/', reassign_detection_log, name='reassign_detection_log'),
    path('cameras/', camera_list, name='camera_list'),
    path('stream/', camera_stream_view, name='camera_stream'),
    path('api/camera/status/', camera_status_api, name='camera_status'),
]