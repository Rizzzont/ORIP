import argparse
import time

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")


def run_benchmark(prompt_text: str):
    print("--- ЗАПУСК ПРОФИЛИРОВАНИЯ ---")
    print(f"Длина входного промпта: {len(prompt_text)} символов.")
    start_time = time.perf_counter()
    stream = client.chat.completions.create(
        model="mlops-bot",
        messages=[{"role": "user", "content": prompt_text}],
        stream=True,
        stream_options={"include_usage": True},
    )

    ttft = None
    usage = None
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content and ttft is None:
            ttft = time.perf_counter() - start_time

    total_duration = time.perf_counter() - start_time
    if ttft is None or usage is None:
        raise RuntimeError("Ollama не вернула текст ответа или статистику токенов.")
    decoding_duration = total_duration - ttft
    token_count = usage.completion_tokens
    tokens_per_second = token_count / decoding_duration if decoding_duration > 0 else 0

    print(f"Входных токенов по данным Ollama: {usage.prompt_tokens}")
    print(f"TTFT (время до первого токена): {ttft:.4f} сек.")
    print(f"Общее время генерации ответа: {total_duration:.4f} сек.")
    print(f"Всего сгенерировано выходных токенов: {token_count}")
    print(f"Скорость генерации: {tokens_per_second:.2f} токенов/сек.")
    print("-" * 45)
    return ttft, tokens_per_second


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=27,
                        help="Повторы длинного фрагмента (в листинге методички 300)")
    args = parser.parse_args()
    prompt_short = "Привет! Назови три главных преимущества MLOps одной строкой."
    prompt_medium = (
        "Опиши подробно, как функционирует Feature Store в Enterprise-системах, "
        "используя следующие ключевые понятия: "
        + "Feast, Redis, ClickHouse, Registry, Materialization, Online Store. " * 30
    )
    prompt_long = (
        "Проанализируй следующий длинный фрагмент технической документации, "
        "выдели ключевые архитектурные уязвимости и сформируй рекомендации: "
        + (
            "Конвейер автоматизации сборки данных Continuous Training. "
            "Мониторинг инференса и детектирование Data Drift с помощью Evidently AI и Prometheus. "
            "Защита API, алгоритмы ограничения частоты запросов Token Bucket и JWT-аутентификация. "
        ) * args.repeats
    )
    for index, (name, prompt) in enumerate([
        ("Короткий контекст", prompt_short),
        ("Средний контекст", prompt_medium),
        ("Длинный контекст (стресс-тест)", prompt_long),
    ], start=1):
        print(f"ЭКСПЕРИМЕНТ {index}. {name}", flush=True)
        run_benchmark(prompt)
    print("Серия стресс-тестов завершена.")
