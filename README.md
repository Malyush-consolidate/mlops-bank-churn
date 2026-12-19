# Rental listing price — MLOps (ДЗ1)

Задача регрессии: оценить стоимость объявления об аренде (`price`) по его характеристикам. Репозиторий сохранён от первой версии проекта; вместо старого банковского датасета используется официальный курс.

## Данные и отсутствие утечки

Yandex Object Storage: bucket `mlops26-course-bucket`, key `prepared/listings.csv`, endpoint `https://storage.yandexcloud.net`, region `ru-central1`. По умолчанию CSV читается напрямую через boto3; скачивание вручную **не требуется**. Валюта в исходной схеме явно не указана, метрики выражены в единицах price.

Признаки: координаты, вместимость, количество комнат/кроватей/ванных, минимальный срок, район, тип объекта и комнаты. `listing_id`, `snapshot_date` не являются признаками; price — цель. Удаляем точные дубликаты; пропуски в численных признаках обрабатывает медианная импутация, категории — most frequent и OneHotEncoder. Преобразования обучаются на train.

Train — все даты до последнего снимка; test — только объявления последнего снимка с ID, отсутствовавшими в предыдущих снимках. Продолжающие публиковаться ID последнего снимка исключаются из test. В коде проверяются непересечение ID и строгий порядок дат. Такое разбиение работает и при появлении нового снимка. Модель — RandomForestRegressor (seed 42); оцениваются MAE, RMSE, R².

## Структура

- `notebooks/01_training.ipynb` — загрузка, очистка, временное разбиение, обучение и оценка.
- `notebooks/02_pipeline.ipynb` — sklearn Pipeline, pickle и доказательство совпадения предсказаний.
- `src/data.py` — загрузка, очистка, разбиение.
- `src/pipeline.py` — единый Pipeline и метрики.
- `src/train.py` — batch-обучение; сохраняет Pipeline и два CSV для анализа.
- `src/api.py` — FastAPI, загрузка готового Pipeline.
- `Dockerfile.train`, `Dockerfile.api`, `compose.yaml` — два контейнера и общий volume.

## Локальный запуск (Python 3.12, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements.api.txt
# Если .env уже настроен, не перезаписывайте его.
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Впишите действительные `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, проверьте параметры S3. Не коммитьте .env, CSV и модели. В локальном проекте .env применяется поверх старых переменных терминала; в контейнерах .env отсутствует, настройки передаются извне.

Откройте оба ноутбука, выберите ядро .venv и выполните Run All. Каждый самостоятельно загружает S3 и обучает модель. Результаты, включённые в ноутбуки, воспроизводятся на предоставленной копии того же CSV. Для диагностики без сети можно **явно** указать локальную копию, не обязательную для проекта:

```powershell
$env:LISTINGS_LOCAL_CSV = (Resolve-Path .\data\listings.csv).Path
python -m src.train
Remove-Item Env:LISTINGS_LOCAL_CSV
```

Для основного S3-запуска без скачивания:

```powershell
python -m src.train
```

Артефакты: `artifacts/model.pkl`, `artifacts/baseline_predictions.csv` (ранний снимок train, базовое распределение), `artifacts/new_predictions.csv` (test, новые ID). Не загружайте недоверенные pickle.

## Docker Compose

Docker Desktop должен быть запущен. MinIO и отдельная внешняя Docker-сеть больше не нужны. Секреты из .env передаются только train на этапе запуска; API только читает модель.

```powershell
docker compose up --build
# В другом терминале:
docker compose ps -a
docker compose logs train
Invoke-RestMethod http://localhost:8000/health
```

Train должен завершиться с кодом 0, после чего API запускается через `depends_on: service_completed_successfully`. Общий named volume `model-artifacts` монтируется в /artifacts; API монтирует его read-only. Swagger: http://localhost:8000/docs.

```powershell
$body = @{
    latitude = 51.51
    longitude = -0.19
    accommodates = 2
    bathrooms = 1
    bedrooms = 1
    beds = 1
    minimum_nights = 4
    neighbourhood_cleansed = "Kensington and Chelsea"
    property_type = "Entire rental unit"
    room_type = "Entire home/apt"
} | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $body
```

Ответ: {"prediction": число} — прогноз price. Неправильный запрос получает 422. Модель загружается при старте, без обучения и без S3.

Обычная остановка: `docker compose down`. Для проверки чистого запуска с заменой локального Docker-артефакта можно удалить volume: `docker compose down --volumes` (это удаляет прежнюю модель) и запустить Compose снова.

## ДЗ2 — MLflow

```powershell
python -m pip install -r requirements.hw2.txt
```

Откройте `notebooks/03_mlflow.ipynb` и выполните Run All в .venv. Два запуска с разными параметрами Random Forest используют то же временное разбиение. В локальной SQLite базе `artifacts/mlflow/tracking.db` сохраняются гиперпараметры, MAE, RMSE, R², а в хранилище артефактов — model/model.pkl каждого запуска. В ноутбуке показаны результаты mlflow.search_runs() именно текущих запусков. UI и сервер не требуются. Локальные артефакты исключены из Git.

Сравнение на test — отчёт об эксперименте, не процедура выбора параметров для production. Для настройки качества необходима отдельная validation выборка.

## Тестирование

```powershell
python -m pip install -r requirements.test.txt
pytest -q
```

Тесты работают на маленьких синтетических данных. S3 заменяется mock-объектом; ни реальные ключи, ни Docker, ни MLflow не используются. Проверяются точные дубли, формат и пропуски, временное разбиение и непересечение ID, обученная на train импутация, обработка новых категорий, сериализация Pipeline с численной точностью и FastAPI TestClient.

## GitHub Actions

Workflow `.github/workflows/tests.yml` запускается при каждом push и pull_request, ставит Python 3.12, зависимости тестов и выполняет pytest. Workflow не требует секретов, Docker, MLflow или полного обучения. После публикации PR проверьте зелёный статус на вкладке Actions.

## Streamlit — анализ инференса

```powershell
python -m pip install -r requirements.hw2.txt
python -m src.train
streamlit run app.py
```

Перейдите по локальному адресу, который выдаст Streamlit (обычно http://localhost:8501). В боковом меню поставьте галочку загрузки локальных CSV из artifacts/ либо загрузите вручную `baseline_predictions.csv` и `new_predictions.csv`; поддерживаются и другие CSV с числовым столбцом прогнозов. Выберите столбец prediction.

Приложение показывает число объектов, среднее, медиану, P10/P90, стандартное отклонение и диапазон; две визуализации — гистограмма (нормированные доли с общими интервалами) и кривые перцентилей для обеих выборок. NaN и некорректные значения исключаются с предупреждением. Истинные цены не обязательны: это анализ распределений, не расчёт качества. Базовый CSV содержит предсказания на раннем снимке train, новый — на временном holdout с новыми ID; различия не равны доказанному падению качества.

## Проверка реализации

На предоставленной копии CSV: исходно 20 151 строка, 960 точных дублей, train 12 570 строк (7 879 ID), test 1 107 строк (1 107 новых ID); пересечение ID равно нулю. При изменении исходного датасета числа изменятся. Метрики и результаты двух запусков MLflow сохранены в ноутбуках. Из-за асимметричного распределения цены MAE и RMSE могут выбирать разные варианты; test не используется для дополнительной настройки.

## Дополнительное задание: статистическое усложнение

`notebooks/04_statistics.ipynb` — сравнение тех же двух заранее заданных конфигураций Random Forest (RF-1 / RF-2 из MLflow) на одинаковом временном holdout. Основная гипотеза: равны ли ожидаемые MAE двух моделей. Для каждого нового listing_id строится парная разница абсолютных ошибок `d = |y - pred_B| - |y - pred_A|`. Один положительный d означает меньшую ошибку A для этого объекта.

```powershell
python -m pip install -r requirements.hw2.txt
pytest -q
```

В VS Code выберите ядро .venv и выполните Run All в 04_statistics.ipynb. Для запуска по умолчанию нужен тот же настроенный S3; локальная копия остаётся только опцией офлайн-проверки.

Что реализовано:
- двухсторонняя гипотеза при alpha=0.05;
- 20 000 парных bootstrap-выборок с seed=42, 95%-й percentile CI разности MAE;
- приближённый bootstrap p-value после центрирования под H0;
- дополнительная проверка парным t-тестом и кластерным bootstrap по районам;
- три графика, сравнение моделей, вывод и ограничения;
- `src/statistical_comparison.py` — функции статистического анализа и пять новых unit-тестов (без S3, серверов или полного обучения).

На предоставленной копии CSV (1 107 тестовых объявлений): MAE RF-1 = 104.0275, MAE RF-2 = 104.7805, разность B−A = +0.7530, 95% CI [-2.3775; 3.6865], bootstrap p-value = 0.6294. Для проверки по 33 районам p-value = 0.6467. Статистически значимая разница при alpha=0.05 не обнаружена; равенство моделей этим не доказано. Bootstrap характеризует неопределённость на тестовых объектах при фиксированных моделях. Поскольку этот test уже использовался в ДЗ2, вывод носит разведочный характер; для независимого подтверждения нужен новый временной holdout.
