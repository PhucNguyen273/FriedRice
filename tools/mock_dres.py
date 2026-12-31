
from __future__ import annotations

import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Mock DRES")

VALID_USERNAME = "student"
VALID_PASSWORD = "student"
SESSION_ID = "mock-session-1"
EVALUATION_ID = "mock-eval"

# KIS hoặc QA, cấu hình trong file .env
MOCK_TASK_GROUP = os.getenv("MOCK_DRES_TASK_GROUP", "KIS").strip().upper()

if MOCK_TASK_GROUP not in {"KIS", "QA"}:
    raise ValueError("MOCK_DRES_TASK_GROUP must be KIS or QA")


def _error(description: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        {"status": False, "description": description},
        status_code=status_code,
    )


def _submission_response(value: str):
    if "trigger-404" in value:
        return _error("unknown answer", 404)

    if "trigger-412" in value:
        return _error("submission window closed", 412)

    if "trigger-202" in value:
        return JSONResponse(
            {
                "status": True,
                "submission": "INDETERMINATE",
                "description": "pending judgement",
            },
            status_code=202,
        )

    if value == "wrong-id":
        return {
            "status": True,
            "submission": "WRONG",
            "description": "incorrect",
        }

    return {
        "status": True,
        "submission": "CORRECT",
        "description": "correct",
    }


@app.post("/api/v2/login")
async def login(request: Request):
    body = await request.json()

    if (
        body.get("username") == VALID_USERNAME
        and body.get("password") == VALID_PASSWORD
    ):
        return {
            "id": "user-1",
            "username": VALID_USERNAME,
            "role": "PARTICIPANT",
            "sessionId": SESSION_ID,
        }

    return _error("invalid credentials", 401)


@app.get("/api/v2/logout")
async def logout():
    return {"status": True, "description": "logged out"}


@app.get("/api/v2/client/evaluation/currentTask/{evaluation_id}")
async def current_task(evaluation_id: str, session: str | None = None):
    if session != SESSION_ID:
        return _error("unauthorized", 401)

    if evaluation_id != EVALUATION_ID:
        return _error("unknown evaluation", 404)

    return {
        "name": "Task 1",
        "taskGroup": MOCK_TASK_GROUP,
        "taskType": "visual" if MOCK_TASK_GROUP == "KIS" else "text",
        "duration": 300,
    }


@app.post("/api/v2/submit/{evaluation_id}")
async def submit(
    evaluation_id: str,
    request: Request,
    session: str | None = None,
):
    if session != SESSION_ID:
        return _error("unauthorized", 401)

    if evaluation_id != EVALUATION_ID:
        return _error("unknown evaluation", 404)

    body = await request.json()
    answers = body.get("answerSets", [{}])[0].get("answers", [])

    if not answers:
        return _error("missing answer", 400)

    answer = answers[0]

    # QA: textual answer
    if MOCK_TASK_GROUP == "QA":
        if "text" not in answer:
            return _error("QA task requires a text answer", 400)

        text = answer["text"].strip()

        if not text:
            return _error("empty text answer", 400)

        return _submission_response(text)

    # KIS: media item answer
    if MOCK_TASK_GROUP == "KIS":
        if "mediaItemName" not in answer:
            return _error("KIS task requires a media item answer", 400)

        media_item_name = answer["mediaItemName"]
        collection_name = answer.get("mediaItemCollectionName")

        if not collection_name:
            return _error("missing collection name", 400)

        if collection_name.lower() != "castle5000":
            return _error("unknown collection", 404)

        return _submission_response(media_item_name)

    return _error("unsupported answer format", 400)


@app.get("/api/v2/status/time")
async def server_time():
    return {"timeStamp": int(time.time() * 1000)}


@app.get("/api/v2/collection/list")
async def collection_list():
    return [
        {
            "id": "col-1",
            "name": "Castle5000",
            "description": "",
            "basePath": "",
            "itemCount": 5000,
        }
    ]


@app.get("/api/v2/collection/{collection_id}")
async def collection(collection_id: str):
    return {
        "collection": {
            "id": collection_id,
            "name": "Castle5000",
            "itemCount": 2,
        },
        "items": [
            {
                "mediaItemId": "m1",
                "name": "08_1002.jpg",
                "type": "IMAGE",
                "collectionId": collection_id,
                "location": "08_1002.jpg",
                "metadata": [],
            },
            {
                "mediaItemId": "m2",
                "name": "08_1010.jpg",
                "type": "IMAGE",
                "collectionId": collection_id,
                "location": "08_1010.jpg",
                "metadata": [],
            },
        ],
    }
