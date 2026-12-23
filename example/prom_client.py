import time

from prometheus_client import Counter, start_http_server

TASKS_PROCESSED = Counter(
    "tasks_processed_total",
    "Total number of processed tasks",
)

if __name__ == "__main__":
    start_http_server(9000)

    while True:
        TASKS_PROCESSED.inc()
        time.sleep(1)
        