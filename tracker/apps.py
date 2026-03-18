import os
import sys
from django.apps import AppConfig


class TrackerConfig(AppConfig):
    name = 'tracker'

    def ready(self):
        import tracker.signals  # noqa: F401

        # Auto-start camera: only in the reloader child (RUN_MAIN=true)
        # or in production (gunicorn/uvicorn) where runserver is not used
        using_runserver = any('runserver' in arg for arg in sys.argv)
        if using_runserver:
            if os.environ.get('RUN_MAIN') == 'true':
                from tracker.camera_stream import camera_service
                camera_service.start(camera_index=0)
        else:
            from tracker.camera_stream import camera_service
            camera_service.start(camera_index=0)
