
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import httpx

from .config import Settings


Verdict = Literal["correct", "wrong", "pending", "rejected", "error"]

_VERDICT_MAP: dict[str, Verdict] = {
    "CORRECT": "correct",
    "WRONG": "wrong",
    "INDETERMINATE": "pending",
    "UNDECIDABLE": "pending",
}


class DresError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class DresAuthError(DresError):
    """DRES rejected the session or login credentials."""

    def __init__(
        self,
        message: str = "DRES session expired, please log in again",
    ):
        super().__init__("dres_unauthorized", message)


@dataclass
class DresUser:
    id: str
    username: str
    role: str
    session_id: str


@dataclass
class DresTask:
    name: str
    task_group: str
    task_type: str
    duration_s: int | None


class DresClient:
    """
    DRES API v2 client.

    Expected configuration:
        DRES_BASE_URL=https://dres.2hbread.com/api/v2

    Endpoint paths are relative to the configured base URL.
    Do not append /api/v2 again.
    """

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        base_url = settings.dres_base_url.rstrip("/")

        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=settings.dres_timeout_s,
            transport=transport,
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # ---------------------------------------------------------
    # LOGIN
    # ---------------------------------------------------------

    async def login(self, username: str, password: str) -> DresUser:
        try:
            resp = await self._client.post(
                "/login",
                json={
                    "username": username,
                    "password": password,
                },
            )
        except httpx.TimeoutException as exc:
            raise DresError(
                "dres_timeout",
                "DRES login timed out",
            ) from exc
        except httpx.RequestError as exc:
            raise DresError(
                "dres_connection_error",
                "Cannot connect to DRES",
            ) from exc

        if resp.status_code == 200:
            try:
                data = resp.json()

                return DresUser(
                    id=str(data["id"]),
                    username=str(data["username"]),
                    role=str(data.get("role", "PARTICIPANT")),
                    session_id=str(data["sessionId"]),
                )
            except (ValueError, KeyError, TypeError) as exc:
                raise DresError(
                    "dres_invalid_response",
                    "DRES login response is invalid",
                ) from exc

        if resp.status_code in (400, 401):
            raise DresAuthError(
                _error_message(
                    resp,
                    "Sai tên đăng nhập hoặc mật khẩu",
                )
            )

        raise DresError(
            "dres_error",
            f"DRES login failed: HTTP {resp.status_code}",
        )

    # ---------------------------------------------------------
    # LOGOUT
    # ---------------------------------------------------------

    async def logout(self, session_id: str) -> None:
        try:
            resp = await self._client.get(
                "/logout",
                params={"session": session_id},
            )
        except httpx.RequestError as exc:
            raise DresError(
                "dres_connection_error",
                "Cannot connect to DRES during logout",
            ) from exc

        if resp.status_code == 401:
            raise DresAuthError()

        if resp.status_code not in (200, 204):
            raise DresError(
                "dres_logout_error",
                f"DRES logout failed: HTTP {resp.status_code}",
            )

    # ---------------------------------------------------------
    # CURRENT TASK
    # ---------------------------------------------------------

    async def current_task(
        self,
        evaluation_id: str,
        session_id: str,
    ) -> DresTask | None:
        try:
            resp = await self._client.get(
                f"/client/evaluation/currentTask/{evaluation_id}",
                params={"session": session_id},
            )
        except httpx.TimeoutException as exc:
            raise DresError(
                "dres_timeout",
                "DRES currentTask request timed out",
            ) from exc
        except httpx.RequestError as exc:
            raise DresError(
                "dres_connection_error",
                "Cannot connect to DRES",
            ) from exc

        if resp.status_code == 404:
            return None

        if resp.status_code == 401:
            raise DresAuthError()

        if resp.status_code != 200:
            raise DresError(
                "dres_error",
                f"DRES currentTask failed: HTTP {resp.status_code}",
            )

        try:
            data = resp.json()

            task_type = str(data.get("taskType", ""))
            task_group = str(data.get("taskGroup", ""))

            # Some DRES deployments identify QA through taskType
            # instead of returning taskGroup="QA".
            if "question" in task_type.lower():
                task_group = "QA"
            elif not task_group and "visual" in task_type.lower():
                task_group = "KIS"

            return DresTask(
                name=str(data["name"]),
                task_group=task_group,
                task_type=task_type,
                duration_s=data.get("duration"),
            )

        except (ValueError, KeyError, TypeError) as exc:
            raise DresError(
                "dres_invalid_response",
                "DRES currentTask response is invalid",
            ) from exc

    # ---------------------------------------------------------
    # SUBMIT KIS / QA
    # ---------------------------------------------------------

    async def submit(
        self,
        evaluation_id: str,
        session_id: str,
        media_item_name: str | None = None,
        collection_name: str | None = None,
        text: str | None = None,
    ) -> tuple[Verdict, str]:
        """
        Submit one of two answer types:

        KIS:
            media_item_name="day1_Kitchen_....jpg"
            collection_name="castle5000"

        QA:
            text="Answer text"

        Exactly one of media_item_name or text is required.
        """

        if (media_item_name is None) == (text is None):
            raise ValueError(
                "Provide exactly one of media_item_name or text"
            )

        if text is not None:
            normalized_text = text.strip()

            if not normalized_text:
                raise ValueError("Text answer cannot be empty")

            answer: dict[str, str] = {
                "text": normalized_text,
            }

        else:
            answer = {
                "mediaItemName": str(media_item_name),
            }

            if collection_name:
                answer["mediaItemCollectionName"] = collection_name

        body = {
            "answerSets": [
                {
                    "answers": [answer],
                }
            ]
        }

        try:
            resp = await self._client.post(
                f"/submit/{evaluation_id}",
                params={"session": session_id},
                json=body,
            )

        except httpx.TimeoutException as exc:
            raise DresError(
                "dres_timeout",
                "DRES request timed out",
            ) from exc

        except httpx.RequestError as exc:
            raise DresError(
                "dres_connection_error",
                "Cannot connect to DRES",
            ) from exc

        if resp.status_code in (200, 202):
            try:
                data = resp.json()
            except ValueError:
                data = {}

            if resp.status_code == 202:
                return (
                    "pending",
                    data.get(
                        "description",
                        "Đã nhận, đang chờ chấm",
                    ),
                )

            verdict = _VERDICT_MAP.get(
                str(data.get("submission", "")).upper(),
                "pending",
            )

            return (
                verdict,
                data.get("description", ""),
            )

        if resp.status_code == 401:
            raise DresAuthError()

        if resp.status_code == 404:
            return (
                "error",
                _error_message(
                    resp,
                    "Không tìm thấy evaluation hoặc tài nguyên trên DRES",
                ),
            )

        if resp.status_code == 412:
            return (
                "rejected",
                _error_message(
                    resp,
                    "DRES từ chối submit (hết giờ hoặc không hợp lệ)",
                ),
            )

        return (
            "error",
            _error_message(
                resp,
                f"DRES trả lỗi không rõ: HTTP {resp.status_code}",
            ),
        )

    # ---------------------------------------------------------
    # SERVER TIME
    # ---------------------------------------------------------

    async def server_time(self) -> int:
        try:
            resp = await self._client.get("/status/time")
            resp.raise_for_status()

            return int(resp.json()["timeStamp"])

        except httpx.HTTPStatusError as exc:
            raise DresError(
                "dres_error",
                f"DRES server time failed: HTTP {exc.response.status_code}",
            ) from exc

        except httpx.RequestError as exc:
            raise DresError(
                "dres_connection_error",
                "Cannot connect to DRES",
            ) from exc

        except (ValueError, KeyError, TypeError) as exc:
            raise DresError(
                "dres_invalid_response",
                "DRES server time response is invalid",
            ) from exc


def _error_message(
    resp: httpx.Response,
    fallback: str,
) -> str:
    try:
        data = resp.json()

        if isinstance(data, dict):
            return str(data.get("description", fallback))

    except (ValueError, TypeError):
        pass

    return fallback
