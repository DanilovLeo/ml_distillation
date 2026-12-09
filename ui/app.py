"""Streamlit UI: проверка SMS через Kafka и история предсказаний из PostgreSQL."""

import json
import os
import time
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import psycopg
import streamlit as st
from confluent_kafka import Producer

DSN = os.getenv("POSTGRES_DSN", "postgresql://sms_user:sms_password@postgres:5432/sms_db")
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "sms.raw")
WAIT_SECONDS = 60


@st.cache_resource
def producer():
    return Producer({"bootstrap.servers": BOOTSTRAP, "broker.address.family": "v4",
                     "enable.idempotence": True, "acks": "all"})


def query(sql, params=None):
    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def send_sms(text):
    message_id = f"ui-{uuid4().hex}"
    payload = {"message_id": message_id, "event_time": datetime.now(timezone.utc).isoformat(), "text": text}
    p = producer()
    p.produce(TOPIC, key=message_id.encode(), value=json.dumps(payload, ensure_ascii=False).encode())
    if p.flush(10):
        raise RuntimeError("Kafka не принял сообщение")
    return message_id


def wait_result(message_id):
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        df = query("SELECT prediction, spam_probability, model_version FROM sms_predictions WHERE message_id = %s",
                   (message_id,))
        if not df.empty:
            return df.iloc[0]
        time.sleep(0.5)
    return None


st.set_page_config(page_title="SMS Spam Filter", page_icon="📩", layout="wide")
st.title("SMS Spam Filter")
check_tab, history_tab = st.tabs(["Проверить SMS", "История и метрики"])

with check_tab:
    text = st.text_area("Текст SMS", placeholder="Congratulations! You have won a free prize...", height=120)
    if st.button("Проверить", type="primary", disabled=not text.strip()):
        with st.spinner("SMS отправлено в Kafka, ждём ответ модели..."):
            result = wait_result(send_sms(text.strip()))
        if result is None:
            st.warning(f"Нет ответа за {WAIT_SECONDS} с. Проверьте, что запущены sms-scorer и db-writer.")
        else:
            if result.prediction == "spam":
                st.error("Спам")
            else:
                st.success("Не спам")
            c1, c2 = st.columns(2)
            c1.metric("Вероятность спама", f"{result.spam_probability:.1%}")
            c2.metric("Версия модели", result.model_version)

with history_tab:
    st.button("Обновить")
    totals = query("SELECT COUNT(*) AS total, COUNT(*) FILTER (WHERE prediction = 'spam') AS spam FROM sms_predictions").iloc[0]
    c1, c2 = st.columns(2)
    c1.metric("Всего SMS", int(totals.total))
    c2.metric("Доля спама", f"{totals.spam / totals.total:.1%}" if totals.total else "—")
    st.subheader("Последние предсказания")
    history = query("""SELECT event_time, text, prediction, ROUND(spam_probability::numeric, 3) AS spam_probability, model_version
                       FROM sms_predictions ORDER BY event_time DESC LIMIT 50""")
    st.dataframe(history, width="stretch", hide_index=True)
