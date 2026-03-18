from django.contrib import admin
from .models import Employee, Camera, DetectionLog, RecognitionSettings


@admin.register(Employee)
class EmployeeAdmin(admin.ModelAdmin):
    list_display = ('id', 'first_name', 'last_name', 'position', 'is_active')
    list_filter = ('is_active',)
    search_fields = ('first_name', 'last_name', 'position')
    list_display_links = ('id', 'first_name', 'last_name')

    def get_queryset(self, request):
        return Employee.all_objects.all()


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ('id', 'name', 'ip_address', 'is_active')
    list_filter = ('is_active',)
    search_fields = ('name', 'ip_address')


@admin.register(DetectionLog)
class DetectionLogAdmin(admin.ModelAdmin):
    list_display = ('id', 'employee', 'camera', 'confidence', 'timestamp')
    list_filter = ('camera',)
    search_fields = ('employee__first_name', 'employee__last_name')
    readonly_fields = ('timestamp',)
    date_hierarchy = 'timestamp'


@admin.register(RecognitionSettings)
class RecognitionSettingsAdmin(admin.ModelAdmin):
    list_display = ('__str__', 'temporal_smoothing', 'smoothing_window')

    def has_add_permission(self, request):
        # Singleton — не даём создать второй объект
        return not RecognitionSettings.objects.exists()

    def has_delete_permission(self, request, obj=None):
        return False
