# Лабораторная работа 4. MLOps
## Работу выполнил: Дементьев А.А. гр. АВТ-313
## Вариант: №6

# Цель

Освоить основы MLOps: учёт и сравнение экспериментов в MLflow, регистрацию и управление версиями моделей, развёртывание сервиса предсказаний с использованием Docker и Docker Compose, проверку его работоспособности, обновление и откат модели.

# Постановка задачи

Разработать воспроизводимый проект машинного обучения в соответствии с индивидуальным вариантом задания. Для этого необходимо:

    Выбрать набор данных, указать источник, определить признаки, целевую переменную и метрики оценки.

    Подготовить данные и организовать корректное разбиение для обучения, выбора модели и итоговой оценки.

    Выполнить не менее шести экспериментов с различными алгоритмами или гиперпараметрами. Сохранить в MLflow параметры, метрики, теги и артефакты запусков.

    Сравнить результаты экспериментов и обосновать выбор модели.

    Зарегистрировать не менее двух версий модели в MLflow Model Registry и назначить выбранной версии alias champion.

    Экспортировать модель вместе с необходимыми преобразованиями данных и реализовать API для получения предсказаний.

    Подготовить Dockerfile, собрать образ и запустить сервис в контейнере.

    Проверить корректные и некорректные запросы, а также совпадение результатов API с результатами экспортированной модели.

    Продемонстрировать обновление сервиса и откат к предыдущей версии без повторного обучения.

    Запустить сервис через Docker Compose, настроить healthcheck и проверить состояние сервиса.

    Зафиксировать зависимости, исходные данные и разбиение выборки для воспроизведения результатов.

# Результаты

## Конечное дерево проекта
```
$ tree -L 3
.
├── compose.yaml
├── Dockerfile
├── expected_predictions.json
├── exported_model
│   ├── conda.yaml
│   ├── metadata.json
│   ├── MLmodel
│   ├── model.skops
│   ├── python_env.yaml
│   └── requirements.txt
├── exported_model_v1
│   ├── conda.yaml
│   ├── metadata.json
│   ├── MLmodel
│   ├── model.skops
│   ├── python_env.yaml
│   └── requirements.txt
├── mlflow-data
│   ├── artifacts
│   │   └── 1
│   └── mlflow.db
├── requirements.txt
├── sample_request.json
├── screenshots
├── src
│   ├── app.py
│   ├── check_api.py
│   ├── evaluate.py
│   ├── export_model.py
│   ├── promote.py
│   └── train.py
├── test_metrics.json
└── venv
    ├── bin
    │   ├── activate
    │   ├── activate.csh
    │   ├── activate.fish
    │   ├── Activate.ps1
    │   ├── alembic
    │   ├── cffi-gen-src
    │   ├── dotenv
    │   ├── f2py
    │   ├── fastapi
    │   ├── flask
    │   ├── fonttools
    │   ├── gunicorn
    │   ├── gunicornc
    │   ├── huey_consumer
    │   ├── idna
    │   ├── mako-render
    │   ├── mlflow
    │   ├── normalizer
    │   ├── numpy-config
    │   ├── pip
    │   ├── pip3
    │   ├── pip3.14
    │   ├── pyftmerge
    │   ├── pyftsubset
    │   ├── python -> /usr/bin/python
    │   ├── python3 -> python
    │   ├── python3.14 -> python
    │   ├── sqlformat
    │   ├── ttx
    │   ├── uvicorn
    │   ├── watchfiles
    │   ├── websockets
    │   └── 𝜋thon -> python
    ├── include
    ├── lib
    │   └── python3.14
    ├── lib64 -> lib
    ├── pyvenv.cfg
    └── share
        └── man

16 directories, 59 files
```

## Установленные программы для работы
<img width="802" height="1068" alt="Screenshot-2026-12-09-21-24-09" src="https://github.com/user-attachments/assets/22a67e98-a9ed-47ec-8a83-23309626dcd8" />

## Установка зависимостей
<img width="612" height="278" alt="Screenshot-2026-12-09-21-25-14" src="https://github.com/user-attachments/assets/c780ba68-7dbb-46ac-888d-6c8578ffe9a6" />
Код 0 означает успешное выполнение команды.

## Проверка версий библиотек
<img width="1136" height="173" alt="Screenshot-2026-12-09-21-25-41" src="https://github.com/user-attachments/assets/0998ea6a-f301-4125-abd9-09f099154f27" />

## Создание папок для данных
<img width="658" height="320" alt="Screenshot-2026-12-09-21-28-45" src="https://github.com/user-attachments/assets/e5589794-6474-4a97-9ac6-652c415fd419" />

## Запуск сервера
<img width="1659" height="149" alt="Screenshot-2026-12-09-21-50-17" src="https://github.com/user-attachments/assets/e2e86883-df15-4b50-bfcb-491a8d0b80b6" />

### Запущенный сервер
<img width="1913" height="1014" alt="Screenshot-2026-12-09-21-50-28" src="https://github.com/user-attachments/assets/916cb29c-6b80-4cfa-9e95-f5e88c93ce65" />

## GUI mlflow
<img width="1926" height="1177" alt="Screenshot-2026-12-09-21-50-53" src="https://github.com/user-attachments/assets/5717fd7e-2a15-4439-82db-a33b0407d48d" />

## Проверка работы
<img width="538" height="196" alt="Screenshot-2026-12-09-21-55-01" src="https://github.com/user-attachments/assets/13086146-9569-4bc1-85e5-a799c7237877" />

## Запуск экспериментов

### Эксперимент 1
<img width="1919" height="1161" alt="Screenshot-2026-12-09-21-57-52" src="https://github.com/user-attachments/assets/42a51c67-1c2b-4430-afbc-bca814fe0f60" />


### Эксперимент 2
<img width="1919" height="1161" alt="Screenshot-2026-12-09-22-02-06" src="https://github.com/user-attachments/assets/e80e6047-80d6-43a8-b803-43559f354854" />


### Эксперимент 3
<img width="1919" height="1161" alt="Screenshot-2026-12-09-22-02-30" src="https://github.com/user-attachments/assets/c2b38f0b-ca13-4e52-90b4-7c483eb5c94d" />


### Эксперимент 4
<img width="1919" height="1161" alt="Screenshot-2026-12-09-22-07-35" src="https://github.com/user-attachments/assets/65046658-a6bc-4776-89d2-282250629516" />


### Эксперимент 5
<img width="1919" height="1161" alt="Screenshot-2026-12-09-22-07-57" src="https://github.com/user-attachments/assets/398f1850-c6c6-4c91-b249-87bd46598e87" />


### Эксперимент 6
<img width="1919" height="1161" alt="Screenshot-2026-12-09-22-12-14" src="https://github.com/user-attachments/assets/99ae2d0c-40d4-43b5-931f-de6b0e183e58" />


### Результаты экспериментов в GUI
<img width="1926" height="1177" alt="Screenshot-2026-12-09-22-27-41" src="https://github.com/user-attachments/assets/9a9dfeba-e2f4-4c86-9596-1e8d600febd6" />


## Создание champion
<img width="615" height="152" alt="Screenshot-2026-12-09-22-24-58" src="https://github.com/user-attachments/assets/22981e0a-2f68-412d-a255-bf83fae221e9" />

### Результат в GUI
<img width="1926" height="1177" alt="Screenshot-2026-12-09-22-27-53" src="https://github.com/user-attachments/assets/45d66ccb-64f7-4e8a-9854-f86622b37121" />

## Экспорт модели
<img width="493" height="765" alt="Screenshot-2026-12-09-22-29-12" src="https://github.com/user-attachments/assets/e54856ff-5289-4661-8630-f54ccdde70d9" />

### Проверка
<img width="464" height="163" alt="Screenshot-2026-12-09-22-29-28" src="https://github.com/user-attachments/assets/0864e421-0a47-4a32-a241-505a23d52343" />

### Метрики
<img width="378" height="226" alt="Screenshot-2026-12-09-22-30-18" src="https://github.com/user-attachments/assets/6322de9f-4d7a-425a-a44f-73b8dcf8223a" />

### Пример запроса
<img width="416" height="1112" alt="Screenshot-2026-12-09-22-30-59" src="https://github.com/user-attachments/assets/44c85949-61ca-461e-959e-d74bd37d2ff5" />

## Docker build для первой модели
<img width="1321" height="1136" alt="Screenshot-2026-12-09-22-43-34" src="https://github.com/user-attachments/assets/a5f0e668-b43a-4092-b310-1887a063b301" />
<img width="781" height="225" alt="Screenshot-2026-12-09-22-50-49" src="https://github.com/user-attachments/assets/2b2b29be-c670-4295-8c2e-a32082e1fbda" />

### Все images
<img width="815" height="259" alt="Screenshot-2026-12-09-22-51-20" src="https://github.com/user-attachments/assets/0d08936a-cf40-4ad5-aee7-7fe104fcca17" />

### ID образа
<img width="815" height="259" alt="Screenshot-2026-12-09-22-51-57" src="https://github.com/user-attachments/assets/6df9325d-7fbe-4351-9a4e-2d0e5e24e1c2" />

### Запуск
<img width="1255" height="489" alt="Screenshot-2026-12-09-22-53-10" src="https://github.com/user-attachments/assets/b92400f5-9a08-46e6-9864-cdb662c7ec30" />

### Проверка работы через curl
<img width="1913" height="265" alt="Screenshot-2026-12-09-22-54-01" src="https://github.com/user-attachments/assets/36e4f399-22b1-49d0-9b76-7a9267bcae59" />
По метаданным видно, что версия -- 1

### Верный POST запрос
<img width="1224" height="150" alt="Screenshot-2026-12-09-22-54-49" src="https://github.com/user-attachments/assets/eb37a52f-49c8-40ef-b553-c9bc7785b933" />

### Проверка API
<img width="1698" height="163" alt="Screenshot-2026-12-09-22-55-07" src="https://github.com/user-attachments/assets/6c2d4b0b-d478-473e-8894-c10ecb590922" />

### Ошибочный POST запрос
<img width="1726" height="174" alt="Screenshot-2026-12-09-22-55-39" src="https://github.com/user-attachments/assets/f7e67843-8da6-43e3-b184-c3bc1ed0a2f8" />

### Результат POST запроса sample_request.json через 127.0.0.1:8000/docs
<img width="1926" height="1177" alt="Screenshot-2026-12-09-22-57-37" src="https://github.com/user-attachments/assets/e0901841-e2bf-4f6c-8db6-4ae3f0cbfaee" />

## Docker образ с новым champion (версия два (2))

### Создание champion версии 2
<img width="622" height="151" alt="Screenshot-2026-12-09-23-03-07" src="https://github.com/user-attachments/assets/5ea78fd9-a7c8-4c4b-a329-e971c524c56e" />

## Экспорт модели
<img width="495" height="732" alt="Screenshot-2026-12-09-23-04-15" src="https://github.com/user-attachments/assets/2999d077-88be-4e64-b59b-af0388a4ad39" />


### Метрики
<img width="495" height="732" alt="Screenshot-2026-12-09-23-05-19" src="https://github.com/user-attachments/assets/4ba59217-bc8b-4a4c-bded-c7da0463a27d" />


### Пример запроса
<img width="584" height="1140" alt="Screenshot-2026-12-09-23-05-31" src="https://github.com/user-attachments/assets/3ec7ec01-c814-4735-bd1a-53bcefdf1f8d" />

### Новый build
<img width="892" height="788" alt="Screenshot-2026-12-09-23-06-06" src="https://github.com/user-attachments/assets/01ad5401-3d53-44aa-99d5-72834242226e" />

### images
<img width="812" height="278" alt="Screenshot-2026-12-09-23-06-27" src="https://github.com/user-attachments/assets/3c26bade-da33-4783-bc2c-cea5d969764f" />

### ID
<img width="812" height="278" alt="Screenshot-2026-12-09-23-06-40" src="https://github.com/user-attachments/assets/2ee50734-000b-48d8-8a4d-4c09d01c8a62" />

### Запуск
<img width="1174" height="208" alt="Screenshot-2026-12-09-23-07-27" src="https://github.com/user-attachments/assets/2a2139d7-a1c4-4244-8d67-60012e2d5183" />

### Проверка работы
<img width="1916" height="174" alt="Screenshot-2026-12-09-23-08-04" src="https://github.com/user-attachments/assets/b577e467-1e40-401a-a865-e28f7bf14993" />
Версия -- 2

## Откат

### Остановка v2 и запуск v1
<img width="1915" height="310" alt="Screenshot-2026-12-09-23-09-00" src="https://github.com/user-attachments/assets/47b74bbc-7523-4421-b35e-803c9d616913" />
Версия -- 1

# Итоги
Идеальные значения val_accuracy = 1.00 и val_f1_macro = 1.00 во всех шести запусках объясняются свойствами датасета Wine: 178 объектов, три хорошо разделимых класса и validation всего из 36 примеров. На такой выборке Logistic Regression и Random Forest почти всегда классифицируют без ошибок, поэтому различия между C и depth не проявляются. Это не ошибка кода и не признак утечки данных — StandardScaler обучается только на train, а test не используется при выборе.

Был произведён запуск моделей в docker-контейнере, проверка её работоспособности, версионирование и откат. 

Чтобы сравнение стало содержательным и правило champion работало осмысленно, в train.py добавлена метрика val_log_loss, чувствительная к уверенности вероятностей, а в promote.py — лексикографическое правило: максимум val_f1_macro, затем минимум val_log_loss. Альтернативно можно перейти на 5-fold кросс-валидацию на dev-выборке и выбирать модель по среднему val_f1_macro с учётом стандартного отклонения. Оба варианта сохраняют главный принцип работы: выбор модели выполняется только по validation, а test используется один раз в evaluate.py после назначения champion.

Для варианта 6 дополнительно изменены гиперпараметры шести запусков (C ∈ {0.01, 0.1, 1}, trees ∈ {100, 200, 300}, depth ∈ {2, 4, 6}) и правило champion. Это обеспечивает воспроизводимое сравнение, обоснованный выбор более простой модели при близких метриках и корректную передачу выбранной версии в экспорт и контейнер Docker.













