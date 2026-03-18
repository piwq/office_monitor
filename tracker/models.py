from django.db import models

# Кастомный менеджер для "Мягкого удаления"
class ActiveEmployeeManager(models.Manager):
    def get_queryset(self):
        # Возвращает только тех, у кого is_active=True
        return super().get_queryset().filter(is_active=True)


class Employee(models.Model):
    first_name = models.CharField(max_length=50, verbose_name="Имя")
    last_name = models.CharField(max_length=50, verbose_name="Фамилия")
    position = models.CharField(max_length=100, verbose_name="Должность")
    is_active = models.BooleanField(default=True, verbose_name="Работает")

    objects = ActiveEmployeeManager()
    all_objects = models.Manager()

    @property
    def avatar_url(self):
        primary = self.photos.filter(is_primary=True).first()
        if primary:
            return primary.photo.url
        first = self.photos.first()
        return first.photo.url if first else None

    def __str__(self):
        return f"{self.first_name} {self.last_name}"

class Camera(models.Model):
    name = models.CharField(max_length=100, verbose_name="Название/Расположение")
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    is_active = models.BooleanField(default=True)

    def __str__(self):
        return self.name

def employee_photo_upload_path(instance, filename):
    """Сохраняем фото в папку по employee_id — так ML скрипт знает чьё фото"""
    return f'employee_photos/emp_{instance.employee_id}/{filename}'


class EmployeePhoto(models.Model):
    employee = models.ForeignKey(Employee, on_delete=models.CASCADE, related_name='photos')
    photo = models.ImageField(upload_to=employee_photo_upload_path, verbose_name="Фото")
    uploaded_at = models.DateTimeField(auto_now_add=True)
    is_primary = models.BooleanField(default=False, verbose_name="Главное фото")

    class Meta:
        ordering = ['-is_primary', '-uploaded_at']

    def __str__(self):
        return f"Фото {self.employee} #{self.pk}"


def detection_snapshot_path(instance, filename):
    emp_id = instance.employee_id or 'unknown'
    return f'detection_snapshots/emp_{emp_id}/{filename}'


class DetectionLog(models.Model):
    # Если сотрудника удалят из базы полностью (через админку), логи останутся (SET_NULL)
    employee = models.ForeignKey(Employee, on_delete=models.SET_NULL, null=True, related_name='detections')
    camera = models.ForeignKey(Camera, on_delete=models.SET_NULL, null=True)
    timestamp = models.DateTimeField(auto_now_add=True, verbose_name="Время фиксации")
    confidence = models.FloatField(verbose_name="Уверенность нейросети (%)")
    snapshot = models.ImageField(
        upload_to=detection_snapshot_path, null=True, blank=True,
        verbose_name="Скриншот момента"
    )

    class Meta:
        ordering = ['-timestamp']
        # Индексы критически важны для скорости выборки, когда строк станет больше миллиона
        indexes = [
            models.Index(fields=['-timestamp']),
            models.Index(fields=['employee', 'camera']),
        ]

    def __str__(self):
        emp_name = self.employee if self.employee else "Удаленный сотрудник"
        return f"{emp_name} на {self.camera} в {self.timestamp.strftime('%H:%M:%S')}"


class RecognitionSettings(models.Model):
    """Singleton — настройки распознавания (управляются через админку)."""
    temporal_smoothing = models.BooleanField(
        default=True,
        verbose_name="Temporal smoothing",
        help_text="Усреднять результаты по последним N кадрам для стабильности (убирает мигание Unknown↔Recognized)"
    )
    smoothing_window = models.PositiveSmallIntegerField(
        default=3,
        verbose_name="Окно сглаживания (кадров)",
        help_text="Сколько последних результатов учитывать при голосовании"
    )

    class Meta:
        verbose_name = "Настройки распознавания"
        verbose_name_plural = "Настройки распознавания"

    def __str__(self):
        return "Настройки распознавания"

    def save(self, *args, **kwargs):
        # Singleton: всегда pk=1
        self.pk = 1
        super().save(*args, **kwargs)

    @classmethod
    def load(cls):
        obj, _ = cls.objects.get_or_create(pk=1)
        return obj