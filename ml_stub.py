import requests
import time
import random

# Настройки
DJANGO_API_URL = "http://127.0.0.1:8000/api/detect/"
# Укажи ID существующих в базе сотрудников и камер
EMPLOYEE_IDS = [1]
CAMERA_IDS = [1]

print("Запуск ML-заглушки. Отправка данных на сервер...")

while True:
    # Имитируем, что камера кого-то распознала
    data = {
        "employee_id": random.choice(EMPLOYEE_IDS),
        "camera_id": random.choice(CAMERA_IDS),
        "confidence": round(random.uniform(85.0, 99.9), 2)  # Уверенность от 85% до 99.9%
    }

    try:
        response = requests.post(DJANGO_API_URL, json=data)
        if response.status_code == 201:
            print(
                f"[+] Отправлено: Сотрудник ID {data['employee_id']} на камере {data['camera_id']} (Уверенность: {data['confidence']}%)")
        else:
            print(f"[-] Ошибка сервера: {response.text}")
    except requests.exceptions.ConnectionError:
        print("[-] Не удалось подключиться к Django. Сервер запущен?")

    # Ждем от 3 до 7 секунд перед следующей детекцией
    time.sleep(random.randint(3, 7))