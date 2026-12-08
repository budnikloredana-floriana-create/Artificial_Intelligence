
from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)

categories = [
    "програмування",
    "штучний інтелект",
    "бази даних",
    "комп'ютерні мережі"
]

model = None


def initialize():
    global model, vectors, chunks, sources, np

    if model is not None:
        return

    import numpy as np
    from sentence_transformers import SentenceTransformer

    if not list(Path("documents").glob("*.txt")):
        raise ValueError("Папка documents не містить текстових документів")

    encoder = SentenceTransformer(
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

    chunks = []
    sources = []

    for file in sorted(Path("documents").glob("*.txt")):
        text = file.read_text(encoding="utf-8-sig")

        for part in text.split("\n\n"):
            if part.strip():
                chunks.append(part.strip())
                sources.append(file.name)

    vectors = encoder.encode(
        chunks,
        normalize_embeddings=True
    )

    np.savez(
        "vector_store.npz",
        vectors=vectors,
        chunks=chunks,
        sources=sources
    )

    with np.load("vector_store.npz") as data:
        vectors = data["vectors"]
        chunks = data["chunks"]
        sources = data["sources"]

    model = encoder

    print("Кількість документів:", len(set(sources)))
    print("Кількість фрагментів:", len(chunks))
    print("Розмір векторів:", vectors.shape)


def generate(prompt):
    import requests

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:1.5b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=300
    )

    response.raise_for_status()
    return response.json()["response"].strip()


def search(text, k=2):
    vector = model.encode(
        text,
        normalize_embeddings=True
    )

    scores = vectors @ vector
    indices = np.argsort(scores)[::-1][:k]

    return [
        (sources[i], chunks[i], float(scores[i]))
        for i in indices
    ]


instruction = """
Визнач категорію наведеного навчального тексту.

Можливі категорії:
програмування
штучний інтелект
бази даних
комп'ютерні мережі

Поверни лише одну назву категорії українською мовою.
Не додавай пояснень.
"""


def prompt_engineering(text):
    prompt = f"""
{instruction}

Текст: {text}

Категорія:
"""

    return generate(prompt)


def rag(text):
    results = search(text)

    context = "\n\n".join(
        chunk for source, chunk, score in results
    )

    prompt = f"""
{instruction}

Використовуй наведений контекст.

Контекст:
{context}

Текст: {text}

Категорія:
"""

    return generate(prompt), results


examples = """
Текст: У Python функція створюється за допомогою def.
Категорія: програмування

Текст: Модель навчається розпізнавати об'єкти на фотографіях.
Категорія: штучний інтелект

Текст: Команда SELECT використовується для отримання записів.
Категорія: бази даних

Текст: Комутатор передає кадри між пристроями локальної мережі.
Категорія: комп'ютерні мережі
"""


def few_shot(text):
    prompt = f"""
{instruction}

Приклади:
{examples}

Текст: {text}

Категорія:
"""

    return generate(prompt)


def normalize(answer):
    answer = answer.lower().strip()
    answer = answer.replace("’", "'").replace("ʼ", "'")
    answer = answer.replace("категорія:", "")
    return answer.strip(" .,!?:;\"'«»*`")


tests = [
    (
        "Цикл for дозволяє повторювати виконання команд.",
        "програмування"
    ),
    (
        "Клас містить атрибути та методи об'єкта.",
        "програмування"
    ),
    (
        "Нейронна мережа навчається на великій кількості даних.",
        "штучний інтелект"
    ),
    (
        "Алгоритм машинного навчання прогнозує майбутні значення.",
        "штучний інтелект"
    ),
    (
        "Первинний ключ однозначно визначає запис у таблиці.",
        "бази даних"
    ),
    (
        "SQL дозволяє додавати та видаляти записи.",
        "бази даних"
    ),
    (
        "Маршрутизатор передає пакети між різними мережами.",
        "комп'ютерні мережі"
    ),
    (
        "DNS перетворює доменні імена на IP-адреси.",
        "комп'ютерні мережі"
    )
]


def save(text):
    print(text)

    with open("results.txt", "a", encoding="utf-8") as file:
        file.write(text + "\n")


def automatic_tests():
    initialize()

    correct = [0, 0, 0]
    table = []

    if Path("results.txt").exists():
        Path("results_backup.txt").write_bytes(
            Path("results.txt").read_bytes()
        )

    Path("results.txt").write_text("", encoding="utf-8")

    save("\nЛАБОРАТОРНА РОБОТА №6")
    save("ПОРІВНЯННЯ PROMPT, RAG ТА FEW-SHOT")

    for i, (text, expected) in enumerate(tests, 1):
        prompt_answer = prompt_engineering(text)
        rag_answer, found = rag(text)
        few_answer = few_shot(text)

        answers = [
            prompt_answer,
            rag_answer,
            few_answer
        ]

        for j, answer in enumerate(answers):
            if normalize(answer) == expected:
                correct[j] += 1

        table.append([
            str(i),
            text,
            expected,
            prompt_answer,
            rag_answer,
            few_answer
        ])

        save("\n" + "=" * 60)
        save(f"Тест №{i}")
        save(f"Текст: {text}")
        save(f"Правильна категорія: {expected}")
        save(f"Prompt Engineering: {prompt_answer}")
        save(f"RAG: {rag_answer}")
        save(f"Імітація Fine-tuning: {few_answer}")

        save("\nЗнайдені фрагменти RAG:")

        for source, chunk, score in found:
            save(f"Джерело: {source}")
            save(f"Подібність: {score:.4f}")
            save(f"Фрагмент: {chunk}")

    save("\nПОРІВНЯЛЬНА ТАБЛИЦЯ")

    header = [
        "№",
        "Вхідні дані",
        "Правильна відповідь",
        "Prompt",
        "RAG",
        "Few-shot"
    ]

    rows = [header] + table

    widths = [
        max(len(row[i]) for row in rows)
        for i in range(6)
    ]

    for row in rows:
        line = " | ".join(
            row[i].ljust(widths[i])
            for i in range(6)
        )

        save(line)

    save("\nТОЧНІСТЬ ПІДХОДІВ")

    methods = [
        "Prompt Engineering",
        "RAG",
        "Імітація Fine-tuning"
    ]

    for name, count in zip(methods, correct):
        accuracy = count / len(tests) * 100

        save(
            f"{name}: {count}/{len(tests)}, "
            f"Accuracy = {accuracy:.2f}%"
        )

    best = max(correct)

    winners = [
        name for name, count in zip(methods, correct)
        if count == best
    ]

    save("\nНайкращий результат: " + ", ".join(winners))
    save("\nРезультати збережено у results.txt")


def interactive():
    initialize()

    while True:
        text = input("\nВведіть текст (0 - вихід): ")

        if text == "0":
            break

        if text.strip():
            save("\nТекст: " + text)
            save("Prompt: " + prompt_engineering(text))

            answer, found = rag(text)

            save("RAG: " + answer)
            save("Few-shot: " + few_shot(text))

            for source, chunk, score in found:
                save(f"Джерело: {source}")
                save(f"Подібність: {score:.4f}")
                save(f"Фрагмент: {chunk}")


def saved_results():
    path = Path("results.txt")

    if not path.exists():
        print("Збережених результатів немає.")
        return

    content = path.read_text(encoding="utf-8-sig")

    print(content)

    if "Вхідні дані" not in content:
        print("\nВхідні дані основних тестів:")

        for i, (text, expected) in enumerate(tests, 1):
            print(f"{i}. {text} — {expected}")


def comparison():
    print("""
=================================================================
ЗАВДАННЯ 6. ПОРІВНЯННЯ ПІДХОДІВ
=================================================================

Критерій                              Prompt  RAG  Few-shot
-----------------------------------------------------------------
Якість результату                     3       4    5
Простота реалізації                   5       3    4
Економність ресурсів                  5       3    4
Швидкість підготовки                  5       3    4
Можливість роботи з новими даними     3       5    3
Контроль результату                   3       4    4

5 — найкращий показник.
Оцінки ручні, для початкового експерименту.
Час і ресурси окремо не вимірювалися.
""")


def analysis():
    print("""
=================================================================
ЗАВДАННЯ 7. АНАЛІЗ ПОЧАТКОВОГО ЕКСПЕРИМЕНТУ
=================================================================

1. Який підхід дав найкращий результат?

Імітація Fine-tuning — 8/8 (100%) після нормалізації.
RAG — 7/8 (87.5%).
Prompt Engineering — 4/8 (50%).

2. Який підхід був найпростішим у реалізації?

Prompt Engineering, оскільки достатньо сформувати
інструкцію для мовної моделі.

3. Який підхід потребував найбільше ресурсів?

У цій реалізації RAG потребує додаткової моделі
embeddings, векторної бази та пошуку інформації.
Ресурси окремо не вимірювалися.

4. У якому випадку достатньо добре сформованого prompt?

Для простих завдань із чіткими вимогами,
які модель може виконати без додаткових даних.

5. Коли доцільно використовувати RAG?

Коли потрібно отримувати відповіді на основі
зовнішніх документів або актуальної інформації.

6. Коли може виникнути потреба у Fine-tuning?

Коли потрібно адаптувати модель до специфічного
стилю, формату або предметної області.

7. Чи завжди складніший підхід дає кращий результат?

Ні. У цьому експерименті RAG поступився Few-shot,
хоча потребував складнішої реалізації.

8. Чи змінився результат після додавання прикладів?

Так. Точність підвищилася з 50% до 100%
на восьми основних тестах.

9. Який підхід доцільно обрати для цієї задачі?

Для класифікації навчальних текстів я обрала б
Few-shot, оскільки він показав найкращий результат.
Перед реальним застосуванням потрібно провести
тестування на більшій кількості прикладів.

=================================================================
ВИЯВЛЕНІ НЕДОЛІКИ
=================================================================

У тесті №3 RAG знайшов нерелевантні фрагменти
з документа networks.txt.

Few-shot отримав 8/8 після нормалізації відповідей,
але лише 3/8 відповідей точно відповідали формату.

У додатковому тесті Few-shot повернув категорію
«нейронні мережі», якої немає у списку.

Точність 100% на восьми тестах не означає,
що модель завжди працює без помилок.

=================================================================
ВИСНОВОК
=================================================================

У лабораторній роботі було досліджено три підходи
до адаптації мовної моделі для класифікації текстів.

Prompt Engineering є найпростішим підходом.
RAG дозволяє використовувати зовнішні документи.
Few-shot дозволяє покращувати результати
за допомогою навчальних прикладів у запиті.

Найкращий результат у проведеному експерименті
показала імітація Fine-tuning.

Few-shot prompting не є справжнім Fine-tuning,
оскільки параметри мовної моделі не змінюються.
""")


def situations():
    print("""
=================================================================
ЗАВДАННЯ 8. ПРАКТИЧНІ СИТУАЦІЇ
=================================================================

СИТУАЦІЯ 1

Потрібно створити генератор рекламних текстів,
який дотримується заданої структури.

Обраний підхід: Prompt Engineering.

Обґрунтування:
Достатньо сформувати інструкцію, у якій зазначено
структуру, стиль, обсяг та вимоги до тексту.


СИТУАЦІЯ 2

Потрібно створити чат-бота, який відповідає
на запитання за внутрішньою документацією компанії.

Обраний підхід: RAG.

Обґрунтування:
RAG знаходить необхідні фрагменти документів
і передає їх мовній моделі для формування відповіді.
Документи можна оновлювати без навчання моделі.


СИТУАЦІЯ 3

Потрібно адаптувати модель до специфічного стилю
написання текстів на основі великого набору прикладів.

Обраний підхід: Fine-tuning.

Обґрунтування:
Додаткове навчання дозволяє адаптувати параметри
моделі до необхідного стилю та особливостей текстів.
""")


def theory():
    print("""
=================================================================
КОНТРОЛЬНІ ЗАПИТАННЯ ТА ВІДПОВІДІ
=================================================================

1. Що таке Prompt Engineering?

Створення та вдосконалення запитів до мовної моделі
для отримання необхідного результату.

2. Що таке RAG?

Підхід, який поєднує пошук зовнішньої інформації
та генерацію відповіді мовною моделлю.

3. Що таке Fine-tuning?

Додаткове навчання попередньо навченої моделі
на спеціально підготовленому наборі даних.

4. У чому відмінність між RAG та Fine-tuning?

RAG додає зовнішній контекст до запиту,
а Fine-tuning змінює параметри моделі.

5. Коли достатньо Prompt Engineering?

Коли модель може виконати задачу за допомогою
правильно сформульованої інструкції.

6. Коли доцільно використовувати RAG?

Коли потрібна інформація із зовнішніх документів
або актуальних джерел.

7. Коли доцільно використовувати Fine-tuning?

Коли необхідно адаптувати модель до певного стилю,
формату або специфічного завдання.

8. Чому RAG не змінює параметри моделі?

Тому що знайдена інформація передається у запит,
а додаткове навчання не виконується.

9. Чи є Few-shot справжнім Fine-tuning?

Ні. Few-shot лише додає приклади до запиту,
не змінюючи параметри мовної моделі.

10. Які ресурси необхідні для Fine-tuning?

Навчальні дані, обчислювальні ресурси,
оперативна пам'ять, час та програмні засоби.

11. Які переваги RAG порівняно з Fine-tuning?

Можливість оновлювати документи без повторного
навчання моделі та використовувати зовнішні джерела.

12. Чи завжди Fine-tuning є найкращим рішенням?

Ні. Для простих завдань достатньо Prompt Engineering,
а для роботи з документами доцільніше використовувати RAG.

13. Як оцінити якість роботи різних підходів?

За кількістю правильних відповідей, точністю,
повнотою та відповідністю вимогам завдання.

14. Чому потрібно використовувати однакові тестові дані?

Щоб забезпечити справедливе порівняння
результатів усіх досліджуваних підходів.
""")


def main():
    actions = {
        "1": automatic_tests,
        "2": interactive,
        "3": saved_results,
        "4": comparison,
        "5": analysis,
        "6": situations,
        "7": theory
    }

    while True:
        print("""
=================================================================
ЛАБОРАТОРНА РОБОТА №6
ПОРІВНЯННЯ PROMPT ENGINEERING, RAG ТА FINE-TUNING
=================================================================

1. Автоматичне тестування
2. Класифікація власного тексту
3. Переглянути збережені результати
4. Порівняння підходів
5. Аналіз результатів
6. Практичні ситуації
7. Контрольні запитання
0. Вихід
""")

        choice = input("Оберіть дію: ").strip()

        if choice == "0":
            print("Роботу програми завершено.")
            break

        if choice not in actions:
            print("Невідома дія.")
            continue

        if choice == "1":
            confirmation = input(
                "Повторити 24 генерації? (так/ні): "
            ).strip().lower()

            if confirmation != "так":
                continue

        try:
            actions[choice]()
        except Exception as error:
            print("Помилка:", error)


if __name__ == "__main__":
    main()
