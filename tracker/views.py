from django.shortcuts import render, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.views.decorators.http import require_POST
from django.core.paginator import Paginator
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .models import Employee, Camera, DetectionLog, EmployeePhoto
from django.http import HttpResponse, HttpResponseNotAllowed, StreamingHttpResponse, JsonResponse
from .forms import EmployeeForm, EmployeeInfoForm
from django.utils import timezone
from datetime import timedelta
from .serializers import DetectionSerializer
import csv
import logging

logger = logging.getLogger(__name__)

@login_required
def dashboard(request):
    latest_logs = DetectionLog.objects.select_related('employee', 'camera').all()[:20]
    employees = Employee.objects.filter(is_active=True).prefetch_related('photos')

    today = timezone.now().date()
    detections_today = DetectionLog.objects.filter(timestamp__date=today).count()
    employees_today = DetectionLog.objects.filter(
        timestamp__date=today, employee__isnull=False
    ).values('employee').distinct().count()
    active_cameras = Camera.objects.filter(is_active=True).count()

    context = {
        'logs': latest_logs,
        'employees': employees,
        'detections_today': detections_today,
        'employees_today': employees_today,
        'active_cameras': active_cameras,
    }
    return render(request, 'tracker/dashboard.html', context)

@login_required
def get_latest_logs(request):
    # Берем свежие 20 записей
    latest_logs = DetectionLog.objects.select_related('employee', 'camera').all()[:20]
    # Рендерим ТОЛЬКО строки таблицы, без всей остальной страницы
    return render(request, 'tracker/partials/_log_rows.html', {'logs': latest_logs})


class ReceiveDetectionAPIView(APIView):
    def post(self, request):
        serializer = DetectionSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        employee_id = serializer.validated_data['employee_id']
        camera_id = serializer.validated_data['camera_id']
        confidence = serializer.validated_data['confidence']

        try:
            employee = Employee.all_objects.get(id=employee_id)
            camera = Camera.objects.get(id=camera_id)

            one_minute_ago = timezone.now() - timedelta(minutes=1)
            recent_log_exists = DetectionLog.objects.filter(
                employee=employee,
                camera=camera,
                timestamp__gte=one_minute_ago
            ).exists()

            if recent_log_exists:
                return Response({"status": "ignored", "message": "Log throttled (spam protection)"},
                                status=status.HTTP_200_OK)

            DetectionLog.objects.create(
                employee=employee,
                camera=camera,
                confidence=confidence
            )
            logger.info("Detection logged: employee=%s camera=%s confidence=%.1f", employee, camera, confidence)
            return Response({"status": "success", "message": "Log saved"}, status=status.HTTP_201_CREATED)

        except Employee.DoesNotExist:
            return Response({"error": "Employee not found"}, status=status.HTTP_404_NOT_FOUND)
        except Camera.DoesNotExist:
            return Response({"error": "Camera not found"}, status=status.HTTP_404_NOT_FOUND)


@login_required
def employee_list(request):
    show_archived = request.GET.get('archived') == '1'
    query = request.GET.get('q', '').strip()

    if show_archived:
        employees = Employee.all_objects.filter(is_active=False).prefetch_related('photos').order_by('first_name')
    else:
        employees = Employee.objects.all().prefetch_related('photos').order_by('first_name')

    if query:
        employees = employees.filter(first_name__icontains=query) | \
                    employees.filter(last_name__icontains=query) | \
                    employees.filter(position__icontains=query)

    return render(request, 'tracker/employee_list.html', {
        'employees': employees,
        'query': query,
        'show_archived': show_archived,
    })


@login_required
@require_POST
def restore_employee(request, pk):
    employee = get_object_or_404(Employee.all_objects, pk=pk)
    employee.is_active = True
    employee.save()
    logger.info("Employee %s (id=%d) restored", employee, pk)
    response = render(request, 'tracker/partials/_employee_row.html', {'employee': employee})
    return response


@login_required
@require_POST
def fire_employee(request, pk):
    """Функция мягкого удаления (только для POST-запросов от HTMX)"""
    employee = get_object_or_404(Employee, pk=pk)
    employee.is_active = False
    employee.save()
    logger.info("Employee %s (id=%d) fired (soft delete)", employee, pk)
    return HttpResponse('')


@login_required
def add_employee(request):
    if request.method == 'POST':
        form = EmployeeForm(request.POST)
        if form.is_valid():
            employee = form.save()
            logger.info("Employee %s created", employee)

            # Рендерим ТОЛЬКО что созданную строку таблицы
            response = render(request, 'tracker/partials/_employee_row.html', {'employee': employee})

            # Магия HTMX: командуем фронтенду "запусти событие closeModal"
            response['HX-Trigger'] = 'closeModal'
            return response
    else:
        form = EmployeeForm()

    # Если это просто GET-запрос, отдаем форму (на будущее, если захочешь загружать форму динамически)
    return render(request, 'tracker/partials/_add_employee_form.html', {'form': form})


@login_required
def event_logs(request):
    """Страница полного журнала событий с фильтрацией"""
    logs = DetectionLog.objects.select_related('employee', 'camera').all()

    emp_id = request.GET.get('employee')
    cam_id = request.GET.get('camera')
    date_from = request.GET.get('date_from')
    date_to = request.GET.get('date_to')

    if emp_id:
        logs = logs.filter(employee_id=emp_id)
    if cam_id:
        logs = logs.filter(camera_id=cam_id)
    if date_from:
        logs = logs.filter(timestamp__date__gte=date_from)
    if date_to:
        logs = logs.filter(timestamp__date__lte=date_to)

    # CSV-экспорт
    if request.GET.get('export') == 'csv':
        response = HttpResponse(content_type='text/csv; charset=utf-8')
        response['Content-Disposition'] = 'attachment; filename="detection_logs.csv"'
        response.write('\ufeff')  # BOM для Excel
        writer = csv.writer(response)
        writer.writerow(['Дата и время', 'Сотрудник', 'Камера', 'Уверенность (%)'])
        for log in logs:
            emp_name = str(log.employee) if log.employee else 'Удалённый сотрудник'
            cam_name = log.camera.name if log.camera else '-'
            writer.writerow([
                log.timestamp.strftime('%d.%m.%Y %H:%M:%S'),
                emp_name,
                cam_name,
                log.confidence,
            ])
        return response

    paginator = Paginator(logs, 25)
    page = request.GET.get('page', 1)
    page_obj = paginator.get_page(page)

    employees = Employee.all_objects.all().order_by('first_name')
    cameras = Camera.objects.all()

    return render(request, 'tracker/event_logs.html', {
        'logs': page_obj,
        'page_obj': page_obj,
        'employees': employees,
        'cameras': cameras,
    })


@login_required
def employee_profile(request, pk):
    """Страница профиля — просмотр или редактирование (?edit=1)"""
    from datetime import date as date_type
    employee = get_object_or_404(Employee.all_objects, pk=pk)
    edit_mode = request.GET.get('edit') == '1'

    today = timezone.now().date()
    selected_date_str = request.GET.get('date', '')
    try:
        selected_date = date_type.fromisoformat(selected_date_str) if selected_date_str else today
    except ValueError:
        selected_date = today

    # Пагинация событий
    all_logs = DetectionLog.objects.filter(employee=employee, timestamp__date=selected_date).order_by('-timestamp')
    paginator = Paginator(all_logs, 10)
    page_obj = paginator.get_page(request.GET.get('page', 1))

    is_present = selected_date == today and all_logs.exists()
    photos = employee.photos.all()

    if request.method == 'POST' and edit_mode:
        form = EmployeeInfoForm(request.POST, instance=employee)
        if form.is_valid():
            form.save()
            # Загрузка новых фото (multiple)
            for f in request.FILES.getlist('new_photos'):
                EmployeePhoto.objects.create(employee=employee, photo=f)
            logger.info("Employee %s profile updated", employee)
            from django.shortcuts import redirect
            return redirect(f"{request.path}?edit=1")
    else:
        form = EmployeeInfoForm(instance=employee)

    return render(request, 'tracker/employee_profile.html', {
        'employee': employee,
        'form': form,
        'photos': photos,
        'today_logs': page_obj,
        'page_obj': page_obj,
        'is_present': is_present,
        'selected_date': selected_date,
        'today': today,
        'edit_mode': edit_mode,
    })


@login_required
def detection_log_detail(request, pk):
    """Детальная страница события детекции."""
    log = get_object_or_404(DetectionLog, pk=pk)
    employees = Employee.all_objects.filter(is_active=True).order_by('first_name')
    return render(request, 'tracker/detection_log_detail.html', {
        'log': log, 'employees': employees,
    })


@login_required
@require_POST
def delete_detection_log(request, pk):
    """Удаление ошибочного лога детекции."""
    log = get_object_or_404(DetectionLog, pk=pk)
    log.delete()
    logger.info("Detection log id=%d deleted by user", pk)
    return HttpResponse('')


@login_required
def reassign_detection_log(request, pk):
    """GET: форма привязки лога к сотруднику. POST: сохраняет изменение."""
    log = get_object_or_404(DetectionLog, pk=pk)
    if request.method == 'POST':
        employee_id = request.POST.get('employee_id')
        if employee_id == '':
            log.employee = None
        else:
            log.employee = get_object_or_404(Employee.all_objects, pk=employee_id)
        log.save(update_fields=['employee'])
        logger.info("Detection log id=%d reassigned to employee_id=%s", pk, employee_id)
        # If called from detail page (HTMX targets reassign-card), re-render reassign card
        if request.headers.get('HX-Target') == 'reassign-card':
            employees = Employee.all_objects.filter(is_active=True).order_by('first_name')
            return render(request, 'tracker/partials/_reassign_success.html', {
                'log': log, 'employees': employees,
            })
        return render(request, 'tracker/partials/_log_row.html', {'log': log})
    # GET ?cancel=1 — restore the row without showing the form
    if request.GET.get('cancel'):
        return render(request, 'tracker/partials/_log_row.html', {'log': log})
    employees = Employee.all_objects.filter(is_active=True).order_by('first_name')
    return render(request, 'tracker/partials/_reassign_log_form.html', {
        'log': log, 'employees': employees,
    })


@login_required
@require_POST
def delete_employee_photo(request, pk, photo_pk):
    photo = get_object_or_404(EmployeePhoto, pk=photo_pk, employee__pk=pk)
    photo.photo.delete(save=False)
    photo.delete()
    return HttpResponse('')


@login_required
@require_POST
def set_primary_employee_photo(request, pk, photo_pk):
    """Устанавливает фото как главное (аватар)."""
    employee = get_object_or_404(Employee.all_objects, pk=pk)
    EmployeePhoto.objects.filter(employee=employee).update(is_primary=False)
    photo = get_object_or_404(EmployeePhoto, pk=photo_pk, employee=employee)
    photo.is_primary = True
    photo.save(update_fields=['is_primary'])
    # Возвращаем обновлённую галерею
    photos = employee.photos.all()
    return render(request, 'tracker/partials/_photo_gallery.html', {
        'photos': photos, 'employee': employee, 'edit_mode': True,
    })


@login_required
@require_POST
def capture_employee_photo(request, pk):
    """Принимает фото с вебкамеры браузера и сохраняет как EmployeePhoto."""
    employee = get_object_or_404(Employee.all_objects, pk=pk)
    photo_file = request.FILES.get('photo')
    if not photo_file:
        return HttpResponse('Файл не передан', status=400)
    emp_photo = EmployeePhoto.objects.create(employee=employee, photo=photo_file)
    logger.info("Webcam photo captured for employee %s (photo_id=%d)", employee, emp_photo.pk)
    # Возвращаем HTML нового фото — HTMX вставит его в галерею
    return render(request, 'tracker/partials/_photo_thumb.html', {
        'photo': emp_photo,
        'employee': employee,
        'edit_mode': True,
    })


@login_required
def edit_employee(request, pk):
    """Редактирование сотрудника (возвращает форму в модальное окно)"""
    employee = get_object_or_404(Employee, pk=pk)

    if request.method == 'POST':
        form = EmployeeForm(request.POST, instance=employee)
        if form.is_valid():
            employee = form.save()
            response = render(request, 'tracker/partials/_employee_row.html', {'employee': employee})
            response['HX-Trigger'] = 'closeEditModal'
            return response
    else:
        form = EmployeeForm(instance=employee)

    return render(request, 'tracker/partials/_edit_employee_form.html', {'form': form, 'employee': employee})


@login_required
def camera_list(request):
    """Страница со списком камер"""
    cameras = Camera.objects.all()
    return render(request, 'tracker/camera_list.html', {'cameras': cameras})


@login_required
def camera_stream_view(request):
    """MJPEG streaming endpoint — live video с распознаванием."""
    from .camera_stream import camera_service
    camera_service.start(camera_index=0)
    response = StreamingHttpResponse(
        camera_service.generate_mjpeg(),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )
    response['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response


@login_required
def camera_status_api(request):
    """JSON статус камеры."""
    from .camera_stream import camera_service
    return JsonResponse({
        'active': camera_service.is_running,
        'has_frame': camera_service.get_jpeg() is not None,
    })