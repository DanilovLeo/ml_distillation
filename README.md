# SMS Spam Filter

Сервис, который в потоке проверяет SMS и помечает спам. Работает в Docker и поднимается одной командой.

## Бизнес-ценность

**Проблема.** Абоненты оператора связи получают спам и фишинговые SMS: «вы выиграли приз», «срочно перезвоните», ссылки на поддельные сайты. Это раздражает пользователей, ведёт к жалобам и уходу к другому оператору, а иногда — к потере денег абонентом.

**Решение.** Каждое SMS по пути к абоненту проходит через модель. Она возвращает вероятность спама, и сообщение с вероятностью от 0.5 помечается как спам. Оператор может скрыть его, пометить в приложении или отправить на проверку.

**Ценность.**
- Абонент защищён от мошенничества, и у него меньше поводов жаловаться.
- Оператор видит на дашборде объём спама и всплески атак в реальном времени.
- Ложные срабатывания редки: на тесте модель ошибочно пометила 3 обычных SMS из 904.

## Архитектура

```mermaid
flowchart LR
    sim["Симулятор SMS"] -->|sms.raw| kafka[("Kafka")]
    ui["UI (Streamlit)"] -->|sms.raw| kafka
    kafka -->|sms.raw| scorer["sms-scorer<br/>BGE-M3 + CatBoost"]
    scorer -->|sms.predictions| kafka
    kafka -->|sms.predictions| writer["db-writer"]
    writer --> pg[("PostgreSQL<br/>sms_predictions")]
    airflow["Airflow<br/>DAG sms_metrics, раз в минуту"] -->|витрина sms_metrics_minute| pg
    pg --> grafana["Grafana"]
    pg --> ui
```

1. Симулятор (или пользователь через UI) отправляет SMS в топик Kafka `sms.raw`.
2. `sms-scorer` читает топик, считает вероятность спама и публикует результат в `sms.predictions`.
3. `db-writer` сохраняет результаты в PostgreSQL, таблица `sms_predictions`.
4. Airflow раз в минуту пересчитывает витрину `sms_metrics_minute`: SMS в минуту, спам и не спам, доля спама.
5. Grafana и UI показывают метрики и историю из PostgreSQL.

## Запуск

```bash
git clone https://github.com/LeoPodgr/SPAM_scorer.git
cd SPAM_scorer
docker compose up --build
```

Первая сборка занимает 10–20 минут: образ `sms-scorer` скачивает модель BGE-M3 (~2 ГБ). Через 1–2 минуты после старта, когда скорер загрузит модель, в UI и Grafana появляются данные.

| Сервис | Адрес | Вход |
|---|---|---|
| UI | http://localhost:8501 | — |
| Grafana | http://localhost:3000/d/sms-monitoring/sms-monitoring | `admin` / `admin` |
| Airflow | http://localhost:8080 | `admin`, пароль: `docker compose exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated` |
| PostgreSQL | `localhost:5432` | `sms_user` / `sms_password`, база `sms_db` |
| Kafka (с хоста) | `localhost:29092` | — |

Остановить: `docker compose down`. Удалить и данные: `docker compose down -v`.

## Компоненты

| Сервис | Технология | Что делает | Подробнее |
|---|---|---|---|
| `kafka`, `kafka-init` | Kafka 7.9 (KRaft) | брокер, топики `sms.raw` и `sms.predictions` | [README_INFRA](README_INFRA.md) |
| `simulator` | Python | шлёт SMS в `sms.raw` раз в 2 с | [README_INFRA](README_INFRA.md) |
| `sms-scorer` | Python, BGE-M3, CatBoost | инференс: читает `sms.raw`, пишет в `sms.predictions` | [ml/README](ml/README.md) |
| `db-writer` | Python | сохраняет предсказания в PostgreSQL | [README_INFRA](README_INFRA.md) |
| `postgres` | PostgreSQL 16 | предсказания и витрина метрик | [init.sql](infra/postgres/init.sql) |
| `airflow` | Airflow 3.1 | DAG `sms_metrics`: витрина по минутам | [DAG](airflow/dags/sms_metrics.py) |
| `grafana` | Grafana 12 | дашборд: SMS в минуту, классы, доля спама | [дашборд](grafana/dashboards/sms-monitoring.json) |
| `ui` | Streamlit | проверка SMS: вердикт и вероятность спама; история предсказаний, всего SMS и доля спама | [ui/app.py](ui/app.py) |

Python-зависимости каждого сервиса лежат в `requirements.txt` в его папке.

## Модель

- **Данные:** SMS Spam Collection (UCI, CC BY 4.0), 5 159 SMS после удаления повторов, деление 80/20.
- **Признаки:** эмбеддинг BGE-M3 (1 024 числа) + длина, число слов, цифр, заглавных букв, `!` и ссылок.
- **Классификатор:** CatBoost, порог 0.5.
- **Качество на 1 032 тестовых SMS:** F1 по спаму 0.969, precision 0.976, recall 0.961. Найдено 123 из 128 спам-сообщений, 3 ложных срабатывания. ([metrics.json](ml/model/metrics.json))
- **Пропускная способность:** 8.94 SMS/с через Kafka на Apple M2 Pro (100 SMS за 11.2 с).

## Пункты повышенной сложности

- **Сервис инференса в связке с брокером:** `sms-scorer` получает SMS только из Kafka и отдаёт результат тоже в Kafka.
- **База данных с ETL по расписанию:** Airflow раз в минуту строит в PostgreSQL витрину `sms_metrics_minute`, её читает Grafana.

## One-pager

[docs/one-pager.pdf](docs/one-pager.pdf)
