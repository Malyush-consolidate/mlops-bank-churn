# Bank Customer Churn — MLOps

Учебный проект бинарной классификации: предсказание оттока клиентов банка (`Exited`: 0 — остался, 1 — ушёл).

## Данные

Источник: [Microsoft Fabric — Bank customer churn CSV](https://synapseaisolutionsa.z13.web.core.windows.net/data/bankcustomerchurn/churn.csv).
Используются 10 признаков; идентификаторы RowNumber, CustomerId и Surname не участвуют в обучении.
Модель: Random Forest. Метрики: accuracy, precision, recall, F1, ROC-AUC.

## Структура проекта

- `notebooks/01_training.ipynb` — чтение из S3, подготовка, обучение, оценка.
- `notebooks/02_pipeline.ipynb` — обучение единого Pipeline, сохранение и проверка загрузки модели.
- `src/pipeline.py` — фабрика Pipeline, метрики, сохранение и загрузка артефакта.
- `src/data.py` — загрузка и проверка данных из S3, выбор признаков.
- `scripts/seed_s3.py` — первоначальная загрузка публичного CSV в S3.
- `.env.example` — шаблон параметров S3 без реальных секретов.
- `src/train.py` — одноразовый batch-процесс обучения.
- `src/api.py` — FastAPI, загрузка готового Pipeline и инференс.
- `Dockerfile.train`, `Dockerfile.api` — отдельные образы обучения и API.
- `compose.yaml` — порядок запуска и общий volume.
- `requirements.runtime.txt`, `requirements.api.txt` — зависимости контейнеров.
- `scripts/lock_runtime.py` — фиксация версий зависимостей обучения.

## Запуск (Python 3.12, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

В `.env` замените оба `REPLACE_WITH_RANDOM_PASSWORD` одним случайным паролем (не менее 8 символов). Для собственного S3 укажите соответствующие endpoint, ключи, bucket и object key. Файл `.env` не коммитится.

Для локального MinIO (Docker Desktop должен быть запущен):

```powershell
docker run -d --name mlops-minio --env-file .env -p 127.0.0.1:9100:9000 -p 127.0.0.1:9101:9001 -v mlops-s3-data:/data minio/minio:latest server /data --console-address ":9001"
python scripts/seed_s3.py
```

Если контейнер уже существует, используйте `docker start mlops-minio` вместо повторного `docker run`; при смене учётных данных контейнер нужно пересоздать. Скрипт наполнения вызывается один раз для подготовки хранилища и заменяет объект по указанному ключу. Ноутбук читает данные непосредственно из S3 через boto3; локальный CSV не требуется.

Откройте `notebooks/01_training.ipynb` в VS Code с расширениями Python и Jupyter, выберите ядро `.venv` и выполните Run All. Предобработка обучается только на train, оценка проводится на test (80/20, stratify, random_state=42).

## Воспроизводимый Pipeline

После настройки S3 откройте `notebooks/02_pipeline.ipynb`, выберите ядро `.venv` и выполните Run All. Ноутбук самостоятельно читает S3, обучает Pipeline только на train, оценивает test и записывает `artifacts/model.pkl` через pickle. После загрузки сравниваются предсказания и вероятности на всей тестовой выборке без повторного обучения. Артефакт исключён из Git; загружайте только доверенные файлы и используйте совместимые версии зависимостей.

## Docker Batch

После первоначальной настройки MinIO и наполнения S3 (см. выше) подключите существующий контейнер MinIO к выделенной Docker-сети. Эти команды выполняются один раз:

```powershell
docker network create mlops-s3-network
docker network connect mlops-s3-network mlops-minio
```

Если сеть или подключение уже существуют, повторять соответствующую команду не нужно. Контейнеры общаются по адресу `http://mlops-minio:9000`, а локальные ноутбуки — по `http://localhost:9100`. Для внешнего S3 задайте `S3_DOCKER_ENDPOINT_URL` в `.env` (пустое значение для AWS S3), создайте указанную Docker-сеть; MinIO в этом случае не требуется. При использовании временных AWS credentials необходима также передача session token в окружение контейнера.

`requirements.runtime.txt` содержит зафиксированные версии основных библиотек обучения и совместимых зависимостей. При обновлении окружения его можно пересоздать командой `python scripts/lock_runtime.py` из активного `.venv`; файл следует коммитить. Ноутбуки можно установить с теми же версиями: `python -m pip install -r requirements.runtime.txt -r requirements.txt`.

```powershell
docker compose up --build train
docker compose ps -a
docker compose logs train
docker compose run --rm --no-deps --entrypoint ls train -lh /artifacts/model.pkl
```

Сервис `train` выполняет `python -m src.train`: читает CSV непосредственно из S3, делит данные 80/20 со stratify, обучает Pipeline на train, печатает метрики test и сохраняет модель в named volume `model-artifacts`. Ожидается завершение `Exited (0)`. Ошибка чтения, обучения или сохранения приводит к ненулевому коду выхода. Файл модели в volume не равен локальному файлу `artifacts/model.pkl` из ноутбука. Секреты передаются при запуске через переменные окружения, `.env` исключён из Git и Docker build context. Не удаляйте volume, если нужно сохранить модель.


## Docker API и полный цикл запуска (ДЗ1)

После подготовки S3, `.env`, загрузки данных и подключения MinIO к сети по инструкции выше выполните из корня проекта:

```powershell
docker compose up --build
```

Compose запускает `train`; только после его успешного завершения (`depends_on: condition: service_completed_successfully`) запускается `api`. Оба сервиса используют named volume `model-artifacts`. API монтирует его только для чтения, загружает Pipeline один раз при старте и не обучает модель. AWS credentials передаются только сервису `train`. API доступен с локального компьютера по порту 8000.

В другом терминале проверьте:

```powershell
docker compose ps -a
Invoke-RestMethod http://localhost:8000/health
```

Ожидается `train: Exited (0)`, `api: Up`, ответ health `{"status":"ok"}`.
Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs).

### Пример POST /predict (PowerShell)

```powershell
$body = @{
    CreditScore = 650
    Geography = "France"
    Gender = "Female"
    Age = 42
    Tenure = 5
    Balance = 100000
    NumOfProducts = 1
    HasCrCard = 1
    IsActiveMember = 0
    EstimatedSalary = 80000
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $body
```

Ответ содержит `prediction` (0 — остался, 1 — ушёл) и `churn_probability` (оценка вероятности класса 1 от 0 до 1). Конкретные значения зависят от обученной модели. Некорректный JSON или отсутствующие обязательные признаки возвращают HTTP 422.

### Проверка запуска без сохранённого артефакта

Остановите только сервисы данного Compose-проекта и удалите его volume с моделью (при необходимости сначала сохраните модель):

```powershell
docker compose down --volumes
docker compose up --build
```

Внешняя сеть `mlops-s3-network` и отдельно запущенный MinIO с датасетом не удаляются этой командой. Для обычной остановки с сохранением модели используйте `docker compose down`.

При использовании приватного GitHub-репозитория предоставьте проверяющему доступ. Не публикуйте `.env`, ключи S3 и обученные артефакты. На новом компьютере создайте собственный `.env` по `.env.example` и повторите подготовку S3 по инструкции выше.
