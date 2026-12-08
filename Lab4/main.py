
import requests
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_FILE = BASE_DIR / "document.txt"
RESULTS_FILE = BASE_DIR / "results.txt"

MODEL = "qwen2.5:3b"
URL = "http://localhost:11434/api/chat"

DOCUMENT = DOCUMENT_FILE.read_text(encoding="utf-8-sig")

TEXT = """
Штучний інтелект дозволяє автоматизувати складні завдання.
Машинне навчання використовує дані для навчання моделей.
Нейронні мережі складаються зі штучних нейронів.
Великі мовні моделі можуть генерувати текст, відповідати
на запитання та узагальнювати інформацію.
Якість відповіді залежить від формулювання запиту,
контексту та параметрів генерації.
Мовні моделі можуть допускати помилки, тому їхні
результати необхідно перевіряти.
"""

DATA = {}


def title(text):
    print("\n" + "=" * 65)
    print(text)
    print("=" * 65)


def save(text):
    with open(RESULTS_FILE, "a", encoding="utf-8") as file:
        file.write(str(text) + "\n\n")


def show(name, text):
    title(name)
    print(text)
    save("=" * 65)
    save(name)
    save(text)


def generate(prompt, temperature=0, top_p=1.0,
             limit=500, json_mode=False, seed=42):

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Відповідай українською мовою. "
                    "Пиши стисло, грамотно та точно. "
                    "Не вигадуй фактів."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": limit,
            "num_ctx": 8192,
            "seed": seed
        }
    }

    if json_mode:
        payload["format"] = "json"

    start = time.perf_counter()

    response = requests.post(
        URL,
        json=payload,
        timeout=600
    )

    response.raise_for_status()

    result = response.json()
    answer = result["message"]["content"].strip()

    elapsed = time.perf_counter() - start

    save("PROMPT:\n" + prompt)
    save(
        f"Temperature: {temperature}; "
        f"Top-p: {top_p}; Seed: {seed}"
    )
    save(f"Час генерації: {elapsed:.2f} с")
    save(
        f"Вхідних токенів: "
        f"{result.get('prompt_eval_count', 'невідомо')}"
    )

    if result.get("done_reason") == "length":
        save("Увага: досягнуто ліміту генерації.")
        print("Увага: досягнуто ліміту генерації.")

    return answer


def compare(name, first, second, criteria):
    prompt = f"""
Порівняй два результати одного завдання.

Результат 1:
{first}

Результат 2:
{second}

Критерії порівняння:
{criteria}

Назви конкретні переваги та недоліки кожного.
Не вигадуй відсутніх результатів.
Зроби короткий висновок.
"""

    result = generate(prompt, limit=500)
    show(name, result)


def task1():
    title("ЗАВДАННЯ 1. PROMPT ENGINEERING")

    simple_prompt = f"""
Проаналізуй текст та визнач його основні ідеї.

{TEXT}
"""

    advanced_prompt = f"""
Ти викладач університету.
Контекст: навчальний матеріал для студентів.

Проаналізуй наведений текст поетапно:

1. Визнач основну тему.
2. Виділи 3-5 ключових ідей.
3. Назви основні поняття.
4. Сформулюй короткий висновок.

Використовуй тільки факти з тексту.
Не додавай сторонньої інформації.
Відповідай українською мовою.
Результат подай у чотирьох окремих розділах.

Текст:
{TEXT}
"""

    show("ЗВИЧАЙНИЙ PROMPT", simple_prompt)
    simple = generate(simple_prompt)
    show("РЕЗУЛЬТАТ ЗВИЧАЙНОГО PROMPT", simple)

    show("ПРОСУНУТИЙ PROMPT", advanced_prompt)
    advanced = generate(advanced_prompt)
    show("РЕЗУЛЬТАТ ПРОСУНУТОГО PROMPT", advanced)

    DATA["Простий prompt"] = simple
    DATA["Просунутий prompt"] = advanced

    compare(
        "ПОРІВНЯННЯ PROMPT",
        simple,
        advanced,
        "Точність, повнота, структура, відповідність тексту."
    )


def task2():
    title("ЗАВДАННЯ 2. ДЕКОМПОЗИЦІЯ")

    general_prompt = f"""
На основі тексту створи три тестові запитання.
Для кожного запитання створи три різні варіанти
відповіді та вкажи одну правильну відповідь.

Текст:
{TEXT}
"""

    general = generate(general_prompt)
    show("РЕЗУЛЬТАТ ОДНОГО PROMPT", general)

    concepts = generate(
        f"Виділи три основні поняття тексту:\n{TEXT}",
        limit=200
    )
    show("ЕТАП 1. ОСНОВНІ ПОНЯТТЯ", concepts)

    facts = generate(
        f"""
Визнач три ключові факти за текстом.

Текст:
{TEXT}

Поняття:
{concepts}
""",
        limit=200
    )
    show("ЕТАП 2. КЛЮЧОВІ ФАКТИ", facts)

    questions = generate(
        f"""
Створи три різні тестові запитання.
Використовуй ці факти:
{facts}
""",
        limit=250
    )
    show("ЕТАП 3. ТЕСТОВІ ЗАПИТАННЯ", questions)

    options = generate(
        f"""
Для кожного запитання створи три різні варіанти
відповіді: А, Б, В. Лише один має бути правильним.

Запитання:
{questions}

Факти:
{facts}
""",
        limit=350
    )
    show("ЕТАП 4. ВАРІАНТИ ВІДПОВІДЕЙ", options)

    final = generate(
        f"""
Сформуй готовий тест із трьох запитань.
Збережи три різні варіанти до кожного.
Вкажи одну правильну відповідь.
Перевір відповіді за початковим текстом.

Текст:
{TEXT}

Запитання:
{questions}

Варіанти:
{options}
""",
        limit=500
    )

    show("ЕТАП 5. ФІНАЛЬНИЙ ТЕСТ", final)

    DATA["Один загальний prompt"] = general
    DATA["Декомпозиція"] = final

    compare(
        "ПОРІВНЯННЯ ДЕКОМПОЗИЦІЇ",
        general,
        final,
        "Правильність запитань, відповідей, повнота, структура."
    )


def task3():
    title("ЗАВДАННЯ 3. ІМІТАЦІЯ ReAct")

    prompt = f"""
Ти навчальний асистент.

Завдання: визнач основні факти тексту
та сформулюй короткий висновок.

Подай результат у п'яти розділах:

1. ЗАВДАННЯ — короткий опис мети.
2. ПЛАН — перелік запланованих дій.
3. ВИКОНАННЯ — виділені факти.
4. ПЕРЕВІРКА — зіставлення фактів із текстом.
5. РЕЗУЛЬТАТ — короткий висновок.

Не використовуй зовнішні інструменти.
Не додавай фактів, яких немає у тексті.

Текст:
{TEXT}
"""

    show("ReAct PROMPT", prompt)

    result = generate(prompt, limit=600)

    show("РЕЗУЛЬТАТ ІМІТАЦІЇ ReAct", result)

    DATA["ReAct"] = result


def task4():
    title("ЗАВДАННЯ 4. СТРУКТУРОВАНИЙ JSON")

    prompt = f"""
Проаналізуй текст.

Поверни тільки JSON такого формату:

{{
    "topic": "Основна тема",
    "key_ideas": ["Ідея 1", "Ідея 2", "Ідея 3"],
    "keywords": ["Поняття 1", "Поняття 2"],
    "conclusion": "Короткий висновок"
}}

Не додавай пояснень поза JSON.

Текст:
{TEXT}
"""

    result = generate(
        prompt,
        limit=500,
        json_mode=True
    )

    show("ОТРИМАНИЙ JSON", result)

    try:
        data = json.loads(result)

        valid = (
            isinstance(data, dict)
            and set(data) == {
                "topic",
                "key_ideas",
                "keywords",
                "conclusion"
            }
            and isinstance(data["topic"], str)
            and bool(data["topic"].strip())
            and isinstance(data["conclusion"], str)
            and bool(data["conclusion"].strip())
            and isinstance(data["key_ideas"], list)
            and 3 <= len(data["key_ideas"]) <= 5
            and all(
                isinstance(x, str) and x.strip()
                for x in data["key_ideas"]
            )
            and isinstance(data["keywords"], list)
            and len(data["keywords"]) >= 2
            and all(
                isinstance(x, str) and x.strip()
                for x in data["keywords"]
            )
        )

        show(
            "ПЕРЕВІРКА JSON",
            "Синтаксис JSON: правильний\n"
            f"Структура JSON: "
            f"{'правильна' if valid else 'неправильна'}"
        )

        show(
            "РОЗІБРАНИЙ JSON",
            json.dumps(
                data,
                ensure_ascii=False,
                indent=4
            )
        )

        DATA["JSON"] = result

    except json.JSONDecodeError as error:
        show("ПОМИЛКА JSON", str(error))


def split_chunks(text, size=250, overlap=0):
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Неправильний розмір фрагмента")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks


def summarize_chunks(chunks, name):
    summaries = []

    show(
        name,
        f"Кількість фрагментів: {len(chunks)}"
    )

    for i, chunk in enumerate(chunks, 1):
        title(f"ОБРОБКА ФРАГМЕНТА {i}/{len(chunks)}")

        summary = generate(
            f"""
Стисло узагальни фрагмент документа.
Збережи основні поняття та важливі факти.
Не додавай сторонньої інформації.

Фрагмент:
{chunk}
""",
            limit=180
        )

        summaries.append(summary)

        show(f"УЗАГАЛЬНЕННЯ ФРАГМЕНТА {i}", summary)

    combined = "\n\n".join(summaries)

    final = generate(
        f"""
На основі узагальнень фрагментів створи
загальне узагальнення документа.

Виділи основні теми та важливі факти.
Не повторюй однакову інформацію.
Не додавай нових фактів.

Узагальнення:
{combined}
""",
        limit=700
    )

    show(f"ЗАГАЛЬНИЙ РЕЗУЛЬТАТ: {name}", final)

    return final


def task5():
    title("ЗАВДАННЯ 5. CONTEXT ENGINEERING")

    show(
        "ІНФОРМАЦІЯ ПРО ДОКУМЕНТ",
        f"Кількість символів: {len(DOCUMENT)}\n"
        f"Кількість слів: {len(DOCUMENT.split())}"
    )

    title("5.1. БЕЗ CHUNKING")

    start = time.perf_counter()

    without = generate(
        f"""
Створи загальне узагальнення документа.
Виділи основні теми та важливі факти.
Не додавай сторонньої інформації.

Документ:
{DOCUMENT}
""",
        limit=700
    )

    without_time = time.perf_counter() - start

    show("РЕЗУЛЬТАТ БЕЗ CHUNKING", without)

    title("5.2. CHUNKING")

    chunks = split_chunks(DOCUMENT, 250, 0)

    start = time.perf_counter()

    with_chunks = summarize_chunks(
        chunks,
        "ЗВИЧАЙНИЙ CHUNKING"
    )

    chunk_time = time.perf_counter() - start

    DATA["Без chunking"] = without
    DATA["Chunking"] = with_chunks

    show(
        "ЧАС ВИКОНАННЯ",
        f"Без chunking: {without_time:.2f} с\n"
        f"З chunking: {chunk_time:.2f} с\n"
        f"Викликів без chunking: 1\n"
        f"Викликів з chunking: {len(chunks) + 1}"
    )

    title("5.3. ПОРІВНЯННЯ")

    prompt = f"""
Порівняй два узагальнення з оригіналом документа.

Оригінал:
{DOCUMENT}

Без chunking:
{without}

З chunking:
{with_chunks}

Оціни:
1. Повноту.
2. Точність.
3. Збереження важливої інформації.
4. Структурованість.
5. Пропущену інформацію.

Назви конкретні відмінності.
Зроби висновок щодо доцільності chunking.
"""

    result = generate(prompt, limit=600)

    show("АНАЛІЗ CHUNKING", result)


def task5_extra():
    title("ДОДАТКОВЕ ЗАВДАННЯ. SLIDING WINDOW")

    if "Chunking" not in DATA:
        normal = summarize_chunks(
            split_chunks(DOCUMENT, 250, 0),
            "ЗВИЧАЙНИЙ CHUNKING"
        )
        DATA["Chunking"] = normal

    chunks = split_chunks(DOCUMENT, 250, 50)

    show(
        "ПАРАМЕТРИ SLIDING WINDOW",
        "Розмір фрагмента: 250 слів\n"
        "Перекриття: 50 слів\n"
        "Крок: 200 слів\n"
        f"Кількість фрагментів: {len(chunks)}"
    )

    sliding = summarize_chunks(
        chunks,
        "SLIDING WINDOW"
    )

    DATA["Sliding window"] = sliding

    compare(
        "CHUNKING ПРОТИ SLIDING WINDOW",
        DATA["Chunking"],
        sliding,
        "Повнота, зв'язність, повторення, збереження фактів."
    )


def task6():
    title("ЗАВДАННЯ 6. ПАРАМЕТРИ ГЕНЕРАЦІЇ")

    prompt = """
Запропонуй три різні ідеї використання
штучного інтелекту в університеті.
Для кожної ідеї напиши коротку назву
та одне речення пояснення.
"""

    groups = {}

    title("6.1. TEMPERATURE")

    for temperature in [0, 0.5, 1]:
        name = f"Temperature = {temperature}"
        answers = []

        for seed in [42, 43]:
            result = generate(
                prompt,
                temperature=temperature,
                top_p=1.0,
                limit=250,
                seed=seed
            )

            show(f"{name}, Seed = {seed}", result)
            answers.append(result)

        groups[name] = answers
        DATA[name] = "\n\n".join(answers)

    title("6.2. TOP-P")

    for top_p in [0.5, 0.8, 1.0]:
        name = f"Top-p = {top_p}"
        answers = []

        for seed in [42, 43]:
            result = generate(
                prompt,
                temperature=0.7,
                top_p=top_p,
                limit=250,
                seed=seed
            )

            show(f"{name}, Seed = {seed}", result)
            answers.append(result)

        groups[name] = answers
        DATA[name] = "\n\n".join(answers)

    for name, answers in groups.items():
        same = answers[0] == answers[1]

        show(
            f"ПОВТОРЮВАНІСТЬ: {name}",
            f"Точний збіг двох відповідей: "
            f"{'так' if same else 'ні'}"
        )

    prompt_compare = f"""
Проаналізуй експерименти з параметрами генерації.

Результати:
{json.dumps(groups, ensure_ascii=False)}

Порівняй відповіді за точністю, креативністю,
різноманітністю та стабільністю.
Для кожного параметра є два запуски.
Враховуй фактичні відповіді, а не лише теорію.
Зроби окремий висновок для temperature та top-p.
"""

    analysis = generate(prompt_compare, limit=650)

    show("АНАЛІЗ ПАРАМЕТРІВ ГЕНЕРАЦІЇ", analysis)


def task7():
    title("ЗАВДАННЯ 7. ЗАГАЛЬНЕ ПОРІВНЯННЯ")

    approaches = [
        "Простий prompt",
        "Просунутий prompt",
        "Декомпозиція",
        "Chunking",
        "Temperature = 0",
        "Temperature = 0.5",
        "Temperature = 1"
    ]

    missing = [
        name for name in approaches
        if name not in DATA
    ]

    if missing:
        print("Спочатку виконай завдання 1, 2, 5 та 6.")
        print("Відсутні результати:", ", ".join(missing))
        return

    table = []

    print("Оцінювання результатів за шкалою від 1 до 5.")
    print("1 — низький показник, 5 — високий.")
    print("Стабільність без повторних тестів — Н/Д.")

    for name in approaches:
        show(f"МАТЕРІАЛ ДЛЯ ОЦІНЮВАННЯ: {name}", DATA[name])

        scores = []

        for criterion in [
            "Якість",
            "Повнота",
            "Стабільність",
            "Креативність"
        ]:
            if criterion == "Стабільність" and not name.startswith(
                "Temperature"
            ):
                scores.append("Н/Д")
                continue

            while True:
                value = input(
                    f"{criterion} (1-5): "
                ).strip()

                if value in ["1", "2", "3", "4", "5"]:
                    scores.append(value)
                    break

                print("Введіть число від 1 до 5.")

        table.append([name] + scores)

    header = (
        f"{'Підхід':<24}"
        f"{'Якість':<10}"
        f"{'Повнота':<10}"
        f"{'Стабільність':<15}"
        f"{'Креативність':<15}"
    )

    lines = [header, "-" * 74]

    for row in table:
        lines.append(
            f"{row[0]:<24}"
            f"{row[1]:<10}"
            f"{row[2]:<10}"
            f"{row[3]:<15}"
            f"{row[4]:<15}"
        )

    result = "\n".join(lines)

    show("ПІДСУМКОВА ТАБЛИЦЯ", result)

    prompt = f"""
Сформулюй висновок лабораторної роботи
на основі фактичних результатів.

Таблиця оцінок:
{result}

Результати:
{json.dumps({name: DATA[name] for name in approaches},
            ensure_ascii=False)}

Поясни:
1. Які техніки покращили якість відповідей.
2. Коли доцільна декомпозиція.
3. Коли потрібен chunking.
4. Як параметри впливають на генерацію.
5. Які параметри підходять для точних
   та творчих завдань.

Н/Д означає, що показник не досліджувався.
Не вигадуй оцінок або результатів.
"""

    conclusion = generate(prompt, limit=600)

    show("ЗАГАЛЬНИЙ ВИСНОВОК", conclusion)


def theory():
    text = """
1. Prompt Engineering — створення та вдосконалення
   запитів до мовних моделей.

2. Декомпозиція — поділ складної задачі на простіші
   підзадачі.

3. ReAct — поєднання міркування та дій.
   У цій роботі використовується імітація підходу.

4. Структурований результат — відповідь у наперед
   визначеному форматі.

5. JSON та XML використовуються для зберігання,
   передавання та автоматичної обробки даних.

6. Context Engineering — організація інформації,
   яка передається мовній моделі.

7. Chunking — поділ тексту на менші фрагменти.

8. Поділ документа дозволяє обробляти великі тексти
   частинами та зменшувати навантаження на контекст.

9. Sliding window — поділ тексту на фрагменти
   з перекриттям сусідніх частин.

10. Temperature — параметр, який впливає
    на випадковість вибору наступного токена.

11. Низька temperature сприяє передбачуваності,
    висока може збільшувати різноманітність.

12. Top-p — обмеження набору можливих токенів
    за їх сумарною ймовірністю.

13. Temperature змінює розподіл ймовірностей,
    а top-p обмежує набір доступних токенів.

14. Низьку temperature використовують для точних,
    структурованих та передбачуваних відповідей.

15. Вища варіативність доцільна для генерації
    творчих текстів, ідей та альтернативних рішень.
"""

    show("КОНТРОЛЬНІ ЗАПИТАННЯ ТА ВІДПОВІДІ", text)


def run_all():
    title("АВТОМАТИЧНЕ ТЕСТУВАННЯ")

    start = time.perf_counter()

    task1()
    task2()
    task3()
    task4()
    task5()
    task5_extra()
    task6()
    task7()
    theory()

    elapsed = time.perf_counter() - start

    show(
        "ЛАБОРАТОРНУ РОБОТУ ВИКОНАНО",
        f"Загальний час: {elapsed:.2f} с\n"
        "Результати збережено у results.txt"
    )


def view_results():
    if RESULTS_FILE.exists():
        title("ЗБЕРЕЖЕНІ РЕЗУЛЬТАТИ")
        print(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        print("Збережених результатів немає.")


def main():
    title("ЛАБОРАТОРНА РОБОТА №4")

    print("PROMPT ENGINEERING")
    print("CONTEXT ENGINEERING")
    print("КЕРУВАННЯ ГЕНЕРАЦІЄЮ")
    print("Буднік Лоредана-Флоріана")
    print("Група 311")
    print("Модель:", MODEL)

    actions = {
        "1": task1,
        "2": task2,
        "3": task3,
        "4": task4,
        "5": task5,
        "6": task5_extra,
        "7": task6,
        "8": task7,
        "9": run_all,
        "10": view_results,
        "11": theory
    }

    while True:
        print("""
1. Просунутий Prompt Engineering
2. Декомпозиція
3. Імітація ReAct
4. Структурований JSON
5. Робота з великим контекстом
6. Sliding window (додаткове завдання)
7. Параметри temperature та top-p
8. Загальне порівняння
9. Повна демонстрація лабораторної
10. Переглянути збережені результати
11. Контрольні запитання
0. Вихід
""")

        choice = input("Оберіть дію: ").strip()

        if choice == "0":
            print("Роботу програми завершено.")
            break

        action = actions.get(choice)

        if action is None:
            print("Неправильний пункт меню.")
            continue

        try:
            action()

        except requests.exceptions.ConnectionError:
            print("Не вдалося підключитися до Ollama.")
            print("Перевірте, чи запущено Ollama.")

        except requests.exceptions.Timeout:
            print("Перевищено час очікування відповіді.")

        except KeyboardInterrupt:
            print("\nВиконання завдання перервано.")

        except Exception as error:
            print("Помилка:", error)


if __name__ == "__main__":
    main()
