import os
import time
from google import genai
from google.genai import types

API_KEY = os.environ["GEMINI_API_KEY"]

client = genai.Client(api_key=API_KEY)
MODEL_ID = "gemini-3.8-flash"


def ask_gemini(prompt: str, system_role: str = None) -> str:
    """Відправляє запит до Gemini API з автоповтором при 503 помилці."""
    config = None
    if system_role:
        config = types.GenerateContentConfig(
            system_instruction=system_role,
            temperature=0.7,
        ) 

    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=config,
            )
            time.sleep(2)
            return response.text.strip()
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                print(f"Сервер зайнятий, чекаємо 10 сек (спроба {attempt + 1}/5)...")
                time.sleep(10)
            else:
                raise e
    raise RuntimeError("Не вдалося отримати відповідь після 5 спроб.")


def main():
    report_lines = []

    def log(title, prompt, answer, sys_role=None):
        block = f"\n{'='*60}\n{title}\n{'='*60}\n"
        if sys_role:
            block += f"[SYSTEM ROLE]: {sys_role}\n"
        block += f"[PROMPT]:\n{prompt}\n\n[ВІДПОВІДЬ GEMINI API]:\n{answer}\n"
        print(block)
        report_lines.append(block)

    # --- ЗАВДАННЯ 3: Удосконалення prompt ---
    p_basic = "Розкажи про Prompt Engineering."
    log("ЗАВДАННЯ 3.1 — Початковий prompt", p_basic, ask_gemini(p_basic))

    p_improved = (
        "Ти — старший викладач кафедри штучного інтелекту. Підготуй коротку пам'ятку для студентів 2 курсу про те, що таке Prompt Engineering.\n"
        "Структура: 1) визначення одним реченням; 2) 3 ключові правила написання хорошого запиту; 3) 1 типова помилка новачків.\n"
        "Обсяг — до 130 слів. Формат: короткі заголовки та маркований список."
    )
    log("ЗАВДАННЯ 3.2 — Вдосконалений prompt", p_improved, ask_gemini(p_improved))

    # --- ЗАВДАННЯ 4: Використання системної ролі (system_instruction) ---
    base_question = "Поясни, що таке REST API та як працює метод POST."
    roles = [
        ("Викладач", "Ти — доброзичливий викладач інформатики. Пояснюй матеріал новачкам за допомогою простих життєвих аналогій, без складного жаргону."),
        ("Програміст", "Ти — Senior Backend-розробник. Відповідай стисло, практично, наведи приклад HTTP-запиту та JSON-тіла."),
        ("Науковець", "Ти — науковець у галузі розподілених обчислювальних систем. Використовуй академічний стиль, посилайся на архітектурні обмеження та принципи ідемпотентності."),
    ]

    for role_name, sys_inst in roles:
        ans = ask_gemini(base_question, system_role=sys_inst)
        log(f"ЗАВДАННЯ 4 — Системна роль: {role_name}", base_question, ans, sys_role=sys_inst)

    with open("results_part2.txt", "w", encoding="utf-8") as f:
        f.writelines(report_lines)

    print("Готово! Решту результатів збережено у файл results_part2.txt")


if __name__ == "__main__":
    main()