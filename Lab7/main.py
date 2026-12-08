
import requests
import json
import re
import ast
import operator
from pathlib import Path

memory_file = Path("memory.json")

if memory_file.exists():
    memory = json.loads(memory_file.read_text(encoding="utf-8"))
else:
    memory = []

operations = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def calculate(node):
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):
            return node.value

    if isinstance(node, ast.BinOp):
        return operations[type(node.op)](
            calculate(node.left),
            calculate(node.right)
        )

    if isinstance(node, ast.UnaryOp):
        return operations[type(node.op)](
            calculate(node.operand)
        )

    raise ValueError("Некоректний вираз")


def calculator(expression):
    tree = ast.parse(expression, mode="eval")
    return calculate(tree.body)


def average(numbers):
    return sum(numbers) / len(numbers)


def generate(messages):
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:3b",
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 1000,
                "num_ctx": 4096
            }
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


def make_plan(question):
    text = question.lower()

    if "середн" in text and "арифметич" in text:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        numbers = [float(x) for x in numbers]

        if numbers:
            return [
                "Визначити числа",
                "Передати числа інструменту Average",
                "Отримати результат обчислення",
                "Пояснити результат"
            ], "average", numbers

    expression = question.replace("×", "*").replace("÷", "/")
    parts = re.findall(r"[0-9+\-*/().\s]+", expression)

    for part in parts:
        part = part.strip().rstrip(".")

        if re.search(r"\d", part) and re.search(r"[+\-*/]", part):
            return [
                "Визначити математичний вираз",
                "Передати вираз калькулятору",
                "Отримати результат",
                "Сформувати відповідь"
            ], "calculator", part

    if "тест" in text:
        plan = [
            "Визначити навчальну тему",
            "Сформувати тестові запитання",
            "Додати варіанти відповідей",
            "Вказати правильні відповіді"
        ]

    elif "план" in text:
        plan = [
            "Визначити тему підготовки",
            "Виділити основні поняття",
            "Розподілити навчальний матеріал",
            "Скласти план підготовки"
        ]

    elif "перш" in text and "завдан" in text:
        plan = [
            "Переглянути історію діалогу",
            "Знайти попереднє завдання",
            "Пояснити його виконання"
        ]

    elif "практик" in text or "завдання" in text:
        plan = [
            "Врахувати попередні повідомлення",
            "Визначити навчальну тему",
            "Запропонувати практичні завдання"
        ]

    else:
        plan = [
            "Проаналізувати запит",
            "Врахувати історію діалогу",
            "Сформувати відповідь"
        ]

    return plan, "none", None


def use_tool(tool, value):
    try:
        if tool == "calculator":
            return calculator(value)

        if tool == "average":
            return average(value)

        return None

    except ZeroDivisionError:
        return "Помилка: ділення на нуль неможливе"

    except Exception:
        return "Помилка: некоректні вхідні дані"


def get_answer(question, plan, tool, value, result):
    text = question.lower()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a university student assistant. "
                "Answer only in Ukrainian. "
                "Follow the latest user request. "
                "Do not change the requested topic. "
                "Use simple, correct and concise explanations. "
                "Use previous messages only when necessary. "
                "Do not change numerical results from tools."
            )
        }
    ]

    independent = (
        tool != "none"
        or ("тест" in text and " з " in text)
        or ("план" in text and " з " in text)
    )

    if not independent:
        for item in memory[-4:]:
            messages.append({
                "role": "user",
                "content": item["question"]
            })

            messages.append({
                "role": "assistant",
                "content": item["answer"]
            })

    prompt = question

    if tool != "none":
        prompt += (
            f"\nІнструмент: {tool}"
            f"\nВхідні дані: {value}"
            f"\nТочний результат: {result}"
            "\nПоясни результат одним коротким реченням."
        )

    elif "тест" in text:
        prompt += (
            "\nСтвори запитання лише за вказаною темою."
            "\nДо кожного запитання додай три варіанти."
            "\nЛише один варіант повинен бути правильним."
            "\nВкажи правильні відповіді."
        )

    elif "план" in text:
        prompt += (
            "\nСклади короткий структурований план."
            "\nНе повторюй однакові пункти."
            "\nНе додавай зайвої інформації."
        )

    elif "перш" in text and "завдан" in text:
        prompt += (
            "\nПоясни саме перше завдання "
            "з останньої відповіді."
            "\nНаведи простий приклад виконання."
        )

    elif "практик" in text:
        prompt += (
            "\nВрахуй попередню навчальну тему."
            "\nЗапропонуй прості конкретні завдання."
        )

    prompt += "\nПлан дій:\n" + "\n".join(plan)
    prompt += "\nВідповідай українською мовою."

    messages.append({
        "role": "user",
        "content": prompt
    })

    return generate(messages)


def save_memory(question, answer):
    memory.append({
        "question": question,
        "answer": answer
    })

    memory_file.write_text(
        json.dumps(memory, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )


def save_result(text):
    with open("results.txt", "a", encoding="utf-8") as file:
        file.write(text + "\n")


def agent(question):
    plan, tool, value = make_plan(question)

    print("\nПлан агента:")

    for i, step in enumerate(plan, 1):
        print(f"{i}. {step}")

    print("\nОбраний інструмент:", tool)

    result = use_tool(tool, value)

    if tool != "none":
        print("Вхідні дані:", value)
        print("Результат інструмента:", result)

    if isinstance(result, str):
        answer = result

    elif tool == "calculator":
        try:
            explanation = get_answer(
                question, plan, tool, value, result
            )
        except requests.RequestException:
            explanation = "Результат отримано калькулятором."

        answer = (
            f"Точний результат: {value} = {result:g}\n"
            f"Пояснення: {explanation}"
        )

    elif tool == "average":
        try:
            get_answer(question, plan, tool, value, result)
        except requests.RequestException:
            pass

        answer = (
            f"Сума чисел: {sum(value):g}\n"
            f"Кількість чисел: {len(value)}\n"
            f"Середнє арифметичне: {result:g}\n"
            f"Обчислення: {sum(value):g} / "
            f"{len(value)} = {result:g}\n"
            "Пояснення: середнє арифметичне "
            "дорівнює сумі чисел, поділеній "
            "на їх кількість."
        )

    else:
        answer = get_answer(
            question, plan, tool, value, result
        )

    print("\nВідповідь агента:")
    print(answer)

    save_memory(question, answer)

    plan_text = "\n".join(
        f"{i}. {step}"
        for i, step in enumerate(plan, 1)
    )

    save_result(
        f"Запит: {question}\n"
        f"План агента:\n{plan_text}\n"
        f"Інструмент: {tool}\n"
        f"Вхідні дані: {value}\n"
        f"Результат інструмента: {result}\n"
        f"Відповідь: {answer}\n"
        + "-" * 60
    )


print("=" * 60)
print("ЛАБОРАТОРНА РОБОТА №7")
print("AI-АГЕНТ: ПОМІЧНИК СТУДЕНТА")
print("Модель: qwen2.5:3b")
print("=" * 60)

while True:
    print("\n1. Запит до агента")
    print("2. Переглянути історію")
    print("3. Очистити історію")
    print("0. Вихід")

    choice = input("\nОберіть дію: ").strip()

    if choice == "1":
        question = input("Введіть завдання: ").strip()

        if question:
            try:
                agent(question)

            except requests.RequestException as error:
                print("Помилка роботи з Ollama:", error)

        else:
            print("Введіть непорожнє завдання")

    elif choice == "2":
        if memory:
            for i, item in enumerate(memory, 1):
                print(f"\nПовідомлення №{i}")
                print("Студент:", item["question"])
                print("Агент:", item["answer"])

        else:
            print("Історія порожня")

    elif choice == "3":
        memory.clear()
        memory_file.write_text("[]", encoding="utf-8")
        print("Історію очищено")

    elif choice == "0":
        print("Роботу агента завершено")
        break

    else:
        print("Невідома команда")
