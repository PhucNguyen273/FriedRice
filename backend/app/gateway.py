
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .config import Settings
from .dres_client import DresAuthError, DresClient, DresError, DresTask, Verdict
from .sessions import LocalSession, SessionStore


DRES_COLLECTION_NAME = "castle5000"
DRES_MEDIA_PREFIX = "day1_Kitchen_"


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class DresGateway:
    """Single interface between a browser session cookie and DRES."""

    def __init__(
        self,
        settings: Settings,
        client: DresClient,
        sessions: SessionStore,
    ):
        self._settings = settings
        self._client = client
        self._sessions = sessions

    def require_session(self, cookie: str | None) -> LocalSession:
        session = self._sessions.resolve(cookie)
        if session is None:
            raise GatewayError(
                401,
                "unauthorized",
                "Chưa đăng nhập hoặc phiên đã hết hạn",
            )
        return session

    async def login(
        self,
        username: str,
        password: str,
    ) -> tuple[str, LocalSession]:
        try:
            user = await self._client.login(username, password)
        except DresAuthError as exc:
            raise GatewayError(401, exc.code, exc.message) from exc
        except DresError as exc:
            raise GatewayError(502, exc.code, exc.message) from exc

        cookie = self._sessions.create(
            dres_session_id=user.session_id,
            dres_user_id=user.id,
            username=user.username,
            role=user.role,
        )
        return cookie, self._sessions.resolve(cookie)

    async def logout(self, cookie: str | None) -> None:
        session = self._sessions.resolve(cookie)

        try:
            if session is not None:
                await self._client.logout(session.dres_session_id)
        finally:
            self._sessions.destroy(cookie)

    async def current_task(
        self,
        cookie: str | None,
    ) -> tuple[DresTask | None, int]:
        session = self.require_session(cookie)

        with self._dres_errors(cookie):
            evaluation_id = self._require_evaluation_id()

            task = await self._client.current_task(
                evaluation_id,
                session.dres_session_id,
            )
            server_time_ms = await self._client.server_time()

        return task, server_time_ms

    async def submit(
        self,
        cookie: str | None,
        image_id: str,
    ) -> tuple[Verdict, str]:
        """Submit a KIS image using its original index ID."""
        session = self.require_session(cookie)

        media_item_name = self._to_dres_media_name(image_id)

        with self._dres_errors(cookie):
            return await self._client.submit(
                evaluation_id=self._require_evaluation_id(),
                session_id=session.dres_session_id,
                media_item_name=media_item_name,
                collection_name=DRES_COLLECTION_NAME,
            )

    async def submit_text(
        self,
        cookie: str | None,
        text: str,
    ) -> tuple[Verdict, str]:
        """Submit a QA textual answer."""
        session = self.require_session(cookie)

        normalized_text = text.strip()
        if not normalized_text:
            raise GatewayError(
                400,
                "empty_answer",
                "Câu trả lời không được để trống",
            )

        with self._dres_errors(cookie):
            return await self._client.submit(
                evaluation_id=self._require_evaluation_id(),
                session_id=session.dres_session_id,
                text=normalized_text,
            )

    @staticmethod
    def _to_dres_media_name(image_id: str) -> str:
        """Convert 08_1002.jpg to day1_Kitchen_08_1002."""
        if not image_id or Path(image_id).name != image_id:
            raise GatewayError(
                400,
                "invalid_image_id",
                "Image ID không hợp lệ",
            )

        image_path = Path(image_id)

        if image_path.suffix.lower() not in {".jpg", ".jpeg"}:
            raise GatewayError(
                400,
                "invalid_image_id",
                "Định dạng ảnh không được hỗ trợ",
            )

        return f"{DRES_MEDIA_PREFIX}{image_path.stem}"

    def _require_evaluation_id(self) -> str:
        evaluation_id = self._settings.dres_evaluation_id

        if not evaluation_id:
            raise GatewayError(
                409,
                "no_evaluation",
                "Chưa cấu hình DRES_EVALUATION_ID",
            )

        return evaluation_id

    @contextmanager
    def _dres_errors(self, cookie: str | None) -> Iterator[None]:
        try:
            yield
        except DresAuthError as exc:
            self._sessions.destroy(cookie)
            raise GatewayError(
                401,
                "session_expired",
                "Phiên DRES đã hết hạn, hãy đăng nhập lại",
            ) from exc
        except DresError as exc:
            raise GatewayError(
                502,
                exc.code,
                exc.message,
            ) from exc
