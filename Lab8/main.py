
import requests
import json
import time
import asyncio
import sys
import traceback
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "qwen2.5:3b"
URL = "http://localhost:11434/api/chat"
BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results.txt"

TOPICS = [
    "Основи Python",
    "Реляційні бази даних",
    "Комп'ютерні мережі"
]


def generate(role, prompt, limit=700):
    response = requests.post(
        URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        role +
                        "\nВідповідай українською мовою. "
                        "Пиши коротко, зрозуміло та правильно. "
                        "Не змінюй задану тему. Не використовуй російську мову. "
                        "У тестах усі варіанти мають бути різними."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": limit,
                "num_ctx": 4096
            }
        },
        timeout=300
    )

    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def save_result(text):
    with RESULTS.open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def show(title, text):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(text)


def planner(topic):
    return generate(
        "Ти агент-планувальник.",
        f"""
Навчальна тема: {topic}

Визнач три основні поняття цієї теми.
Склади короткий план підготовки матеріалу.

План повинен містити:
1. Основні поняття.
2. Пояснення понять.
3. Створення трьох тестових запитань.
4. Перевірку правильності.

Не створюй сам навчальний матеріал.
Поверни лише план.
""",
        350
    )


def executor(topic, plan):
    return generate(
        "Ти агент-виконавець.",
        f"""
Навчальна тема: {topic}

План планувальника:
{plan}

Виконай цей план.

Створи:
1. Три основні поняття теми.
2. Коротке пояснення кожного поняття.
3. Три тестові запитання.
4. Три різні варіанти відповіді до кожного.
5. Одну правильну відповідь до кожного.

Усі запитання повинні відповідати темі.
""",
        800
    )


def reviewer(topic, material):
    return generate(
        "Ти агент-перевіряльник.",
        f"""
Навчальна тема: {topic}

Матеріал виконавця:
{material}

Перевір:
1. Відповідність темі.
2. Правильність пояснень.
3. Наявність трьох запитань.
4. Відмінність варіантів відповідей.
5. Правильність відповідей.

Спочатку напиши короткий висновок перевірки.
Потім напиши повний виправлений матеріал.

Використовуй формат:

ПЕРЕВІРКА:
Результат перевірки.

ФІНАЛЬНИЙ МАТЕРІАЛ:
Поняття, пояснення, три тести та відповіді.
""",
        1100
    )


def multi_agent(topic):
    start = time.perf_counter()

    show("ПОЧАТКОВЕ ЗАВДАННЯ", topic)

    print("\nПланувальник працює...", flush=True)
    plan = planner(topic)
    show("АГЕНТ-ПЛАНУВАЛЬНИК", plan)

    task = (
        f"Підготувати навчальний матеріал з теми "
        f"'{topic}' за отриманим планом."
    )

    show("ПІДЗАДАЧА ДЛЯ ВИКОНАВЦЯ", task)

    print("\nВиконавець працює...", flush=True)
    material = executor(topic, plan)
    show("АГЕНТ-ВИКОНАВЕЦЬ", material)

    print("\nПеревіряльник працює...", flush=True)
    review = reviewer(topic, material)

    parts = review.split("ФІНАЛЬНИЙ МАТЕРІАЛ:", 1)

    if len(parts) == 2:
        verification = parts[0].strip()
        final = parts[1].strip()
    else:
        verification = (
            "Перевіряльник повернув результат "
            "без окремого заголовка."
        )
        final = review

    show("РЕЗУЛЬТАТ ПЕРЕВІРКИ", verification)
    show("ФІНАЛЬНИЙ РЕЗУЛЬТАТ", final)

    elapsed = time.perf_counter() - start

    print(f"\nЧас виконання: {elapsed:.2f} с")
    print("Кількість викликів LLM: 3")

    save_result(
        f"\nТема: {topic}\n"
        f"План:\n{plan}\n"
        f"Підзадача:\n{task}\n"
        f"Результат виконавця:\n{material}\n"
        f"Перевірка:\n{verification}\n"
        f"Фінальний результат:\n{final}\n"
        f"Час: {elapsed:.2f} с\n"
        f"Кількість викликів LLM: 3\n"
        + "=" * 60
    )

    return final, elapsed


def single_agent(topic):
    start = time.perf_counter()

    result = generate(
        "Ти навчальний AI-агент.",
        f"""
Підготуй навчальний матеріал з теми: {topic}.

Самостійно визнач основні поняття,
поясни три поняття,
створи три тестові запитання,
додай три різні варіанти до кожного,
вкажи одну правильну відповідь
і перевір правильність матеріалу.
""",
        1100
    )

    elapsed = time.perf_counter() - start

    show("РЕЗУЛЬТАТ ОДНОГО АГЕНТА", result)

    print(f"\nЧас виконання: {elapsed:.2f} с")
    print("Кількість викликів LLM: 1")

    save_result(
        f"\nОдин агент. Тема: {topic}\n"
        f"{result}\n"
        f"Час: {elapsed:.2f} с\n"
        + "=" * 60
    )

    return result, elapsed


def compare(topic):
    show("ПОРІВНЯННЯ АГЕНТІВ", topic)

    single, single_time = single_agent(topic)
    multi, multi_time = multi_agent(topic)

    comparison = (
        f"Тема: {topic}\n"
        f"Один агент: {single_time:.2f} с\n"
        f"Мультиагентна система: {multi_time:.2f} с\n"
        "Виклики LLM: 1 проти 3\n"
        "Окремий планувальник: ні / так\n"
        "Окремий перевіряльник: ні / так\n"
        "Складність реалізації: нижча / вища"
    )

    show("ПОРІВНЯЛЬНІ РЕЗУЛЬТАТИ", comparison)

    analysis = generate(
        "Ти аналітик результатів AI-систем.",
        f"""
Тема: {topic}

Результат одного агента:
{single}

Результат мультиагентної системи:
{multi}

Час одного агента: {single_time:.2f} с.
Час трьох агентів: {multi_time:.2f} с.

Порівняй якість, правильність, повноту,
час виконання, складність реалізації
та можливість перевірки.

Поясни, чи завжди доцільно
використовувати декількох агентів.
""",
        500
    )

    show("АНАЛІЗ ПОРІВНЯННЯ", analysis)

    save_result(
        f"\n{comparison}\n"
        f"Аналіз:\n{analysis}\n"
        + "=" * 60
    )


async def mcp_demo():
    question = "Обчисли середнє арифметичне чисел 12, 18, 25, 30."

    show("ДЕМОНСТРАЦІЯ MCP", question)

    server = StdioServerParameters(
        command=sys.executable,
        args=["-u", str(BASE_DIR / "mcp_server.py")],
        cwd=str(BASE_DIR)
    )

    if not (BASE_DIR / "mcp_server.py").is_file():
        raise FileNotFoundError("Не знайдено mcp_server.py")

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            available = await session.list_tools()

            tools = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.inputSchema
                }
                for tool in available.tools
            ]

            show(
                "ІНСТРУМЕНТИ MCP SERVER",
                json.dumps(tools, ensure_ascii=False, indent=2)
            )

            decision = await asyncio.to_thread(
                generate,
                "Ти AI-агент, який обирає MCP-інструмент.",
                f"""
Запит: {question}

Доступні інструменти:
{json.dumps(tools, ensure_ascii=False)}

Обери потрібний інструмент та його аргументи.

Поверни лише JSON такого формату:
{{"tool": "average", "arguments": {{"numbers": [1, 2]}}}}

Використовуй числа саме із запиту.
""",
                250
            )

            show("РІШЕННЯ AI-МОДЕЛІ", decision)

            try:
                begin = decision.index("{")
                end = decision.rindex("}") + 1
                data = json.loads(decision[begin:end])

                tool_name = data["tool"]
                arguments = data["arguments"]

                if tool_name not in ["calculator", "average"]:
                    raise ValueError("Невідомий інструмент")

                if tool_name != "average":
                    raise ValueError("Неправильний вибір інструмента")

                if arguments.get("numbers") != [12, 18, 25, 30]:
                    raise ValueError("Неправильні аргументи")

            except (ValueError, KeyError, TypeError, AttributeError):
                print("\nМодель повернула некоректний виклик.")
                print("Використано резервний виклик MCP.")

                tool_name = "average"
                arguments = {
                    "numbers": [12, 18, 25, 30]
                }

            print("\nMCP Client надсилає запит до MCP Server.")
            print("Інструмент:", tool_name)
            print("Аргументи:", arguments)

            result = await session.call_tool(
                tool_name,
                arguments=arguments
            )

            output = "\n".join(
                item.text
                for item in result.content
                if item.type == "text"
            )

            show("РЕЗУЛЬТАТ MCP SERVER", output)

            if result.isError:
                save_result(f"\nПомилка MCP:\n{output}\n")
                raise RuntimeError(output)

            answer = await asyncio.to_thread(
                generate,
                "Ти навчальний AI-помічник.",
                f"""
Запит користувача: {question}

Інструмент MCP повернув результат:
{output}

Поясни результат одним коротким реченням.
Не змінюй числове значення.
""",
                200
            )

            show("ФІНАЛЬНА ВІДПОВІДЬ AI", answer)

            save_result(
                f"\nДЕМОНСТРАЦІЯ MCP\n"
                f"Запит: {question}\n"
                f"Рішення моделі: {decision}\n"
                f"Інструмент: {tool_name}\n"
                f"Аргументи: {arguments}\n"
                f"Результат MCP: {output}\n"
                f"Відповідь: {answer}\n"
                + "=" * 60
            )


def run_tests():
    for number, topic in enumerate(TOPICS, 1):
        show(f"ТЕСТ №{number}", topic)
        multi_agent(topic)

    print("\nУсі три тестові задачі виконано.")
    print("Результати збережено у results.txt")


def theory():
    show(
        "ТЕОРЕТИЧНІ ВІДОМОСТІ",
        """
Мультиагентна система — система, у якій
декілька агентів працюють над спільною задачею.

Планувальник — визначає план роботи.
Виконавець — виконує отриману підзадачу.
Перевіряльник — перевіряє та виправляє результат.

MCP — Model Context Protocol.
Стандартизує доступ AI-систем до зовнішніх
інструментів, ресурсів та даних.

MCP Client — підключається до сервера,
отримує перелік інструментів та викликає їх.

MCP Server — надає інструменти та ресурси.

Tool — функція для виконання певної операції.

Resource — дані, доступні через MCP.

Один агент:
Переваги — простота, менше викликів моделі.
Недоліки — немає окремого етапу перевірки.

Мультиагентна система:
Переваги — спеціалізація, розподіл задач,
окремий етап перевірки.
Недоліки — більша складність та витрати часу.

MCP:
Переваги — стандартизований доступ
до зовнішніх інструментів та ресурсів.
Недоліки — необхідність налаштування
клієнта та сервера.

MCP може використовуватися як одним агентом,
так і мультиагентною системою.
"""
    )


print("=" * 60)
print("ЛАБОРАТОРНА РОБОТА №8")
print("МУЛЬТИАГЕНТНІ СИСТЕМИ ТА ПРОТОКОЛ MCP")
print("Модель:", MODEL)
print("=" * 60)

while True:
    print("\n1. Мультиагентна система")
    print("2. Один AI-агент")
    print("3. Порівняння агентів")
    print("4. Демонстрація MCP")
    print("5. Автоматичне тестування")
    print("6. Теоретичні відомості")
    print("7. Повна демонстрація лабораторної")
    print("8. Переглянути збережені результати")
    print("0. Вихід")

    choice = input("\nОберіть дію: ").strip()

    try:
        if choice in ["1", "2", "3"]:
            topic = input("Введіть навчальну тему: ").strip()

            if not any(c.isalpha() for c in topic):
                print("Введіть навчальну тему словами, а не номер меню.")
                continue

            if choice == "1":
                multi_agent(topic)

            elif choice == "2":
                single_agent(topic)

            else:
                compare(topic)

        elif choice == "4":
            asyncio.run(mcp_demo())

        elif choice == "5":
            run_tests()

        elif choice == "6":
            theory()

        elif choice == "7":
            asyncio.run(mcp_demo())
            run_tests()
            compare("Основи Python")
            theory()

            print("\nПовну демонстрацію завершено.")

        elif choice == "8":
            if RESULTS.exists():
                print(RESULTS.read_text(encoding="utf-8"))
            else:
                print("Результатів ще немає.")

        elif choice == "0":
            print("Роботу програми завершено.")
            break

        else:
            print("Невідома команда.")

    except Exception:
        traceback.print_exc()
