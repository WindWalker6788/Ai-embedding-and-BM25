import json
import logging
from fastapi.responses import PlainTextResponse
from rapidfuzz.distance import Levenshtein
from rank_bm25 import BM25Okapi
from fastapi import FastAPI, Body, Header, HTTPException
from openai import OpenAI
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import select
from database import Base, engine, SessionLocal
from pgvector.sqlalchemy import Vector
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)


class Retriver(Base):
    __tablename__ = "storage"

    id: Mapped[int] = mapped_column(primary_key=True)

    data: Mapped[str]

    title: Mapped[str]

    source: Mapped[str]

    embedding: Mapped[list[float]] = mapped_column(Vector(768))


Base.metadata.create_all(engine)

app = FastAPI()

client = OpenAI(
    base_url="http://localhost:11434/v1/",
    api_key="Gemma", )


class Document(BaseModel):
    data: str

    title: str

    source: str


def get_embedding(text: str) -> list[float]:
    result = client.embeddings.create(model="nomic-embed-text", input=text)

    return result.data[0].embedding


@app.post("/save-document")
def save_document(request: Document):
    vector = get_embedding(request.data)

    save = Retriver(data=request.data, title=request.title, source=request.source, embedding=vector)

    with SessionLocal() as db:
        db.add(save)
        db.commit()
        logging.info("Документ сохранен")

    return {"message": "Документ успешно сохранён"}


def load_message(vector: list[float]) -> list[Retriver]:
    with SessionLocal() as db:
        result = db.scalars(select(Retriver).order_by(Retriver.embedding.cosine_distance(vector)).limit(3)).all()

    return result


def find_document(text: str):  ##BM25

    document = []

    with SessionLocal() as db:
        result = db.scalars(select(Retriver)).all()

    for doc in result:
        tokens = doc.data.lower().split()
        document.append(tokens)

    if not document:
        return []

    bm25 = BM25Okapi(document)

    query = text.lower().split()

    correct = correct_query(query, document)

    scores = bm25.get_scores(correct)

    indices = scores.argsort()[::-1][:3]

    found_documents = []

    for i in indices:
        found_documents.append(result[i])

    return found_documents


def correct_query(query, document):
    vocabulary = set()

    for doc in document:
        vocabulary.update(doc)

    corrected_query = []

    for word in query:
        if word in vocabulary:
            corrected_query.append(word)
            continue

        best_word = word
        min_distance = 2

        for candidate in vocabulary:
            distance = Levenshtein.distance(word, candidate)

            if distance < min_distance:
                min_distance = distance
                best_word = candidate
        corrected_query.append(best_word)

    return corrected_query

def hybrid_searcher(load, word):

    scores = {}

    for rank, doc in enumerate(load, start=1):

        scores[doc.id] = 1/(60 + rank)

    for rank, doc in enumerate(word, start=1):

        scores[doc.id] = scores.get(doc.id, 0) + 1/(60 + rank)

    sorted_id = sorted(scores, key=scores.get, reverse=True)

    documents = {}

    for doc in load:
        documents[doc.id] = doc

    for doc in word:
        documents[doc.id] = doc

    found_documents = []

    for i in sorted_id[:3]:

        found_documents.append(documents[i])


    return found_documents



@app.post("/information")
def getinformation(request: str = Body(..., media_type="text/plain"),
                   temperature: float = Header(
                       default=0.5,
                       ge=0,
                       le=1,
                       alias="temperature",
                   )):
    context = []

    word = find_document(request)

    logging.info("Создан запрос по BM25")

    vector = get_embedding(request)

    logging.info("Создан вектор")

    load = load_message(vector)

    logging.info("Сообщение в базей найдено")

    found_documents = hybrid_searcher(load, word)

    if not found_documents:
        raise HTTPException(
            status_code=404,
            detail="Подходящий документ не найден"
        )
    else:
        logging.info("Документ найден")

        for doc in found_documents:
            context.append(doc.data)

        context = "\n".join(context)

    try:
        result = client.chat.completions.create(
            model="gemma3:4b",
            messages=[
                {
                    "role": "system",
                    "content": "Ты эксперт по кошкам и собакам, который разбирается в породах, дресировке"
                               "Отвечай только на русском языке. "
                               "Не придумывай факты и даты. "
                               "Пиши обычным текстом без Markdown. "
                               "Не используй символы #, *, списки и заголовки. "
                               "Не делай переносы строк. "

                },
                {
                    "role": "user",
                    "content": f"Вопрос пользователя: {request}\nИнформация из базы знаний: {context}"
                }],

            temperature=temperature
        )

        answer = result.choices[0].message.content

        logging.info("Ответ от Gemma успешно получен")



    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PlainTextResponse(answer.strip())
