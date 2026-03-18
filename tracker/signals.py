import os
import glob
import logging

from django.conf import settings
from django.db.models.signals import post_save, post_delete
from django.dispatch import receiver

from .models import EmployeePhoto

logger = logging.getLogger(__name__)


def _clear_deepface_cache():
    """Удаляет .pkl файлы DeepFace, чтобы эмбеддинги пересчитались."""
    pattern = os.path.join(settings.MEDIA_ROOT, 'employee_photos', '*.pkl')
    for pkl_file in glob.glob(pattern):
        os.remove(pkl_file)
        logger.info("DeepFace cache removed: %s", pkl_file)


@receiver(post_save, sender=EmployeePhoto)
def invalidate_cache_on_save(sender, **kwargs):
    _clear_deepface_cache()


@receiver(post_delete, sender=EmployeePhoto)
def invalidate_cache_on_delete(sender, **kwargs):
    _clear_deepface_cache()
