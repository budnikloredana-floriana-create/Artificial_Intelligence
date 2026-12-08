
from pathlib import Path
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

chunks = []
sources = []

for file in sorted(Path("documents").glob("*.txt")):
    text = file.read_text(encoding="utf-8-sig")
    parts = text.split("\n\n")

    for part in parts:
        if part.strip():
            chunks.append(part.strip())
            sources.append(file.name)

if not chunks:
    print("Помилка: документи не знайдено")
    exit()

print("Кількість документів:", len(set(sources)))
print("Кількість фрагментів:", len(chunks))

vectors = model.encode(chunks, normalize_embeddings=True)

np.savez(
    "vector_store.npz",
    vectors=vectors,
    chunks=chunks,
    sources=sources
)

data = np.load("vector_store.npz")

vectors = data["vectors"]
chunks = data["chunks"]
sources = data["sources"]

print("Розмір векторів:", vectors.shape)
print("Векторне сховище створено")


def search(question, k=2):
    query_vector = model.encode(
        question,
        normalize_embeddings=True
    )

    scores = vectors @ query_vector
    indices = np.argsort(scores)[::-1][:k]

    return [
        (sources[i], chunks[i], float(scores[i]))
        for i in indices
    ]


def generate(prompt, system):
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:1.5b",
            "messages": [
                {
                    "role": "system",
                    "content": system
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 200
            }
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


def rag(question):
    results = search(question)

    if not results or results[0][2] < 0.3:
        return results, "У базі знань немає потрібної інформації."

    context = "\n\n".join(
        str(text)
        for source, text, score in results
    )

    system = (
        "You are a question answering assistant. "
        "Answer in Ukrainian. "
        "Use only the provided context. "
        "Select the sentence that directly answers the question. "
        "Copy the relevant sentence without changing its meaning. "
        "Do not invent information. "
        "If the context does not contain the answer, write: "
        "У базі знань немає потрібної інформації."
    )

    prompt = f"""
Контекст:
{context}

Запитання:
{question}

Наведи речення з контексту, яке відповідає на запитання.
"""

    answer = generate(prompt, system)

    return results, answer


def test(question):
    results, answer = rag(question)

    output = f"\nЗапитання: {question}\n"

    for source, text, score in results:
        output += f"\nДжерело: {source}\n"
        output += f"Подібність: {score:.4f}\n"
        output += f"Фрагмент: {text}\n"

    output += f"\nВідповідь RAG: {answer}\n"
    output += "-" * 60 + "\n"

    print(output)

    with open("results.txt", "a", encoding="utf-8") as file:
        file.write(output)


questions = [
    "Що таке штучний інтелект?",
    "Які існують види машинного навчання?",
    "З яких шарів складається нейронна мережа?",
    "Як працює RAG?",
    "Для чого використовуються embeddings?"
]

Path("results.txt").write_text("", encoding="utf-8")

print("\nТЕСТУВАННЯ RAG-СИСТЕМИ")

for question in questions:
    test(question)

print("\nЗАПИТ ПОЗА БАЗОЮ ЗНАНЬ")

test("Яка столиця Канади?")

print("\nПОРІВНЯННЯ ВІДПОВІДЕЙ")

question = "Яка основна перевага RAG?"

without_rag = generate(
    question,
    "Answer the question briefly and clearly in Ukrainian."
)

results, with_rag = rag(question)

comparison = (
    f"\nЗапитання: {question}\n"
    f"\nБез RAG: {without_rag}\n"
    f"\nЗ RAG: {with_rag}\n"
)

print(comparison)

with open("results.txt", "a", encoding="utf-8") as file:
    file.write(comparison)

while True:
    question = input("\nВведіть запитання (0 - вихід): ")

    if question == "0":
        break

    if question.strip():
        test(question)

print("Роботу програми завершено")
