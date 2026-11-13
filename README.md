# Airbnb Price Prediction, ML-пайплайн и Docker

## 1. Описание проекта

Проект представляет собой ML-пайплайн для прогнозирования стоимости аренды жилья.

В проекте реализованы:

1) Загрузка данных напрямую из S3 хранилища с помощью boto3.

2) Предварительная обработка и анализ данных.

3) Обучение модели регрессии CatBoost.

4) Создание Pipeline для обработки признаков и прогнозирования.

5) Сохранение обученной модели в формате pickle.

6) Автоматизированное обучение модели в Docker.

7) REST API для получения предсказаний на FastAPI.

8) Оркестрация обучения и API с помощью Docker Compose.

## 2. Структура проекта

Структура репозитория:

```text
ML-DLops-HW/
│
├── notebooks/
│   ├── 01_training.ipynb
│   └── 02_pipeline.ipynb
│
├── src/
│   ├── __init__.py
│   ├── train.py
│   ├── api.py
│   ├── model.py
│   └── s3_utils.py
│
├── models/
│   └── model.pkl
│
├── Dockerfile
├── Dockerfile_api
├── compose.yaml
│
├── requirements.txt
├── requirements-docker.txt
├── .env.example
├── .gitignore
└── README.md
```

**Назначение основных компонентов:**

- `notebooks/` — ноутбуки обучения и разработки Pipeline.
- `src/train.py` — загрузка данных, обучение и оценка модели.
- `src/api.py` — FastAPI-сервис для получения предсказаний.
- `src/model.py` — реализация ML Pipeline.
- `src/s3_utils.py` — загрузка данных из S3.
- `Dockerfile` — образ для обучения модели.
- `Dockerfile_api` — образ для API.
- `compose.yaml` — запуск и взаимодействие Docker-сервисов.
- `models/model.pkl` — сохранённая обученная модель.

Файл `model.pkl` создаётся автоматически при запуске обучения и не обязан храниться в Git.


## 3. Требования

1) Для работы с проектом необходимы:

2) Python 3.11 или новее.

3) Docker Desktop.

4) Git.

5) Доступ к S3-совместимому хранилищу.

## 4. Клонирование репозитория

`git clone https://github.com/den4ger/ML-DLops-HW.git`

`cd ML-DLops-HW`

## 5. Настройка локального окружения

Создание виртуального окружения:

`python -m venv .venv`

Активация:

`.venv\Scripts\Activate.ps1`

Установка зависимостей:

`pip install -r requirements.txt`

## 6. Настройка доступа к S3

Исходные данные хранятся в S3-совместимом хранилище Yandex Cloud.

В корне проекта необходимо создать файл .env на основе .env.example.

Пример содержимого:

AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_ENDPOINT_URL=https://storage.yandexcloud.net
AWS_DEFAULT_REGION=ru-central1

S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv

Вместо your_access_key и your_secret_key необходимо указать собственные учётные данные S3.

**ВАЖНО**: файл .env содержит секреты и не должен попадать в Git. Используйте .env.example как шаблон без реальных ключей.

Загрузка датасета происходит непосредственно из S3 с помощью boto3. Предварительное скачивание файла вручную не требуется.

## 7. Обучение модели

Локальный запуск

Для запуска обучения из Python:

`python -m src.train`

Скрипт выполняет следующие действия:

1) Загружает данные из S3.

2) Удаляет дубликаты.

3) Разделяет данные на обучающую и тестовую выборки с учётом группировки по listing_id.

4) Обучает CatBoost Pipeline.

5) Рассчитывает метрики качества.

6) Сохраняет обученную модель в models/model.pkl.

7) Запуск обучения в Docker

Для сборки образа обучения:

`docker compose build train`

Для запуска обучения:

`docker compose run --rm train`

Контейнер получает параметры доступа к S3 из .env, выполняет обучение и сохраняет модель в Docker volume.

## 8. FastAPI  сервис предсказаний

В проекте реализован REST API на FastAPI.

GET	/health	Проверка состояния API и загрузки модели

POST	/predict	Получение предсказания стоимости жилья


## 9. Запуск проекта через Docker Compose

Рекомендуемый способ запуска всего проекта:

`docker compose up --build`

Docker Compose автоматически выполняет следующую последовательность:

1) Собирает Docker-образ для обучения из Dockerfile.

2) Собирает отдельный Docker-образ для API из Dockerfile_api.

3) Запускает сервис train.

4) Загружает данные из S3 и обучает модель.

5) Сохраняет model.pkl в общий Docker volume.

7) Дожидается успешного завершения обучения.

8) Запускает сервис api.

Для управления порядком запуска используется depends_on с условием service_completed_successfully.

Сервисы train и api используют общий Docker volume, поэтому API получает доступ к обученной модели.

API не выполняет повторное обучение. При старте он загружает готовый Pipeline из volume.

После запуска API доступен по адресу:

http://localhost:8000

Интерактивная документация Swagger:

http://localhost:8000/docs

## 10. Работа с API

### Проверка состояния API

Отправить GET-запрос:

`GET http://localhost:8000/health`

Ожидаемый ответ:

{
  "status": "ok",
  "model_loaded": true
}
`

### Получение предсказания

Для получения прогноза необходимо отправить POST-запрос:

`http://localhost:8000/predict`

Пример JSON-запроса:
`
{
  "latitude": 55.7512,
  "longitude": 37.6184,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Tverskoy",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
`

Пример ответа:

`{
  "predicted_price": 93.02
}`

Значение предсказания зависит от обученной модели и входных признаков.

### Валидация входных данных

Для проверки входных параметров используется Pydantic.

Например, параметр accommodates должен быть строго больше нуля.

При передаче некорректных данных API возвращает: `422 Unprocessable Entity`

## 11. Управление Docker

Остановка контейнеров:

`docker compose down`

Просмотр состояния сервисов:

`docker compose ps`

Просмотр логов API:

`docker compose logs -f api`

Просмотр логов обучения:

`docker compose logs train`

Удаление контейнеров и Docker volumes:

`docker compose down -v`

**Внимание**: команда docker compose down -v удаляет общий volume с обученной моделью. При следующем полном запуске модель будет обучена заново.

## 12. Качество модели

Для оценки качества CatBoost Pipeline использовалась тестовая выборка.

Метрика | Значение

MAE | 89.4913

RMSE | 343.0677

R² | 0.2526

## 13. Дополнительная информация

- Данные загружаются напрямую из S3.

- Учётные данные S3 передаются через переменные окружения.

- Файл .env не включается в Git.

- Модель создаётся автоматически при обучении.

- model.pkl хранится в общем Docker volume.

- API загружает готовую модель и не выполняет обучение.

- Docker Compose обеспечивает запуск API только после успешного завершения обучения.

- Для обучения и предсказаний используется один и тот же сериализованный Pipeline.