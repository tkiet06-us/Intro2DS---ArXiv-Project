"""``S2Client``: gọi Semantic Scholar có giãn cách giữa các request, retry và backoff.
"""

import logging
import math
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import requests

from src.m1_crawling.s2.models import (
    MAX_BACKOFF_SECONDS,
    RETRY_STATUS,
    S2Error,
    S2Settings,
)

logger = logging.getLogger(__name__)


# Lỗi do CHÍNH request của ta sai (URL/header hỏng): thử lại bao nhiêu lần cũng vô ích nên ném ngay.
# Mọi RequestException còn lại (Timeout, ConnectionError, ChunkedEncodingError,
# ContentDecodingError...) là lỗi tạm thời: chờ rồi thử lại.
_NON_RETRYABLE_REQUEST_ERRORS = (
    requests.exceptions.InvalidURL,
    requests.exceptions.InvalidSchema,
    requests.exceptions.MissingSchema,
    requests.exceptions.InvalidHeader,
    requests.exceptions.URLRequired,
)


class S2Client:
    """Client gọi S2 có giãn cách giữa các request, retry và backoff.

    Mọi request tới S2 PHẢI đi qua get_json để không ai vô tình gọi quá nhanh.

    An toàn khi dùng chung giữa nhiều luồng: khoảng cách giữa hai lần BẮT ĐẦU request luôn
    >= delay_seconds, bất kể luồng nào gọi. Tuy vậy cách đơn giản nhất vẫn là mỗi nguồn
    (arXiv, S2) một client riêng và mỗi client chỉ một luồng, vì hai nguồn có giới hạn độc lập.
    """

    def __init__(
        self,
        settings: S2Settings | None = None,
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Khởi tạo client.

        Args:
            settings: Tham số gọi API; None thì dùng mặc định.
            session: Đối tượng có phương thức get giống requests.Session (test truyền bản giả).
            sleep: Hàm ngủ; test truyền bản giả để không phải chờ thật.
            clock: Đồng hồ đơn điệu; test truyền bản giả để kiểm tra delay chính xác.
        """
        self._settings = settings or S2Settings()
        # Không hard-code khóa trong code: lấy từ cấu hình hoặc biến môi trường.
        self._api_key = self._settings.api_key or os.environ.get("S2_API_KEY")
        self._session = session or requests.Session()
        self._sleep = sleep
        self._clock = clock
        # -inf để request đầu tiên không bao giờ phải chờ.
        self._last_call = -math.inf
        self._lock = threading.Lock()

    def _wait_turn(self) -> None:
        # Giữ khóa trong lúc ngủ: luồng đến sau phải xếp hàng, nên hai request không bao giờ
        # bắt đầu cách nhau ít hơn delay. Chỉ ngủ phần còn thiếu vì thời gian xử lý giữa hai
        # request cũng được tính vào delay.
        with self._lock:
            remaining = self._settings.delay_seconds - (self._clock() - self._last_call)
            if remaining > 0:
                self._sleep(remaining)
            self._last_call = self._clock()

    @staticmethod
    def _backoff(attempt: int) -> float:
        # Chờ lâu dần: 2s, 4s, 8s, ... tối đa MAX_BACKOFF_SECONDS.
        return float(min(2**attempt, MAX_BACKOFF_SECONDS))

    def _retry_wait(self, response: Any, attempt: int) -> float:
        # Ưu tiên Retry-After của server; thiếu hoặc sai dạng thì dùng backoff mũ.
        try:
            return float(response.headers["Retry-After"])
        except (KeyError, ValueError, TypeError):
            return self._backoff(attempt)

    def _request_with_retry(
        self,
        method: str,
        path: str,
        params: dict[str, Any],
        json_body: Any = None,
    ) -> dict[str, Any] | list[Any] | None:
        """Gửi HTTP request (GET hoặc POST) tới S2 với retry và backoff.

        Args:
            method: "GET" hoặc "POST".
            path: Đường dẫn sau base_url.
            params: Tham số trên URL.
            json_body: Body JSON cho POST; None với GET.

        Returns:
            Kết quả JSON (dict hoặc list), hoặc None khi HTTP 404.

        Raises:
            S2Error: Khi vẫn gặp lỗi tạm thời sau max_retries lần.
            requests.HTTPError: Với lỗi không thể thử lại (400, 401, 403...).
        """
        headers = {"x-api-key": self._api_key} if self._api_key else {}
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        url = f"{self._settings.base_url}{path}"
        max_retries = self._settings.max_retries
        for attempt in range(1, max_retries + 1):
            self._wait_turn()
            try:
                if method == "POST":
                    response = self._session.post(
                        url,
                        params=params,
                        headers=headers,
                        json=json_body,
                        timeout=self._settings.timeout,
                    )
                else:
                    response = self._session.get(
                        url, params=params, headers=headers, timeout=self._settings.timeout
                    )
            except _NON_RETRYABLE_REQUEST_ERRORS:
                raise
            except requests.RequestException as exc:
                reason, wait = f"lỗi mạng ({type(exc).__name__})", self._backoff(attempt)
            else:
                status = response.status_code
                if status == 200:
                    try:
                        return response.json()
                    except ValueError:
                        # 200 nhưng thân phản hồi hỏng (bị cắt, trang lỗi HTML của proxy...).
                        reason, wait = "JSON hỏng", self._backoff(attempt)
                elif status == 404:
                    return None
                elif status in RETRY_STATUS:
                    reason, wait = f"HTTP {status}", self._retry_wait(response, attempt)
                else:
                    response.raise_for_status()  # 400/401/403: thử lại cũng vô ích
                    # Mã bất thường dưới 400 (hiếm): coi là tạm thời và thử lại.
                    reason, wait = f"HTTP {status} bất thường", self._backoff(attempt)
            logger.warning("%s khi gọi %s (lần %d/%d)", reason, path, attempt, max_retries)
            # Lần cuối thì không ngủ nữa: ngủ xong cũng chẳng còn lần thử nào.
            if attempt < max_retries:
                self._sleep(wait)
        raise S2Error(f"Hết {max_retries} lần thử ({reason}): {path}")

    def get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any] | None:
        """Gọi GET tới S2 và trả JSON đã giải mã.

        Args:
            path: Đường dẫn sau base_url, ví dụ "/paper/arXiv:1706.03762/references".
            params: Tham số trên URL.

        Returns:
            Dict JSON, hoặc None khi S2 không có dữ liệu (HTTP 404).

        Raises:
            S2Error: Khi vẫn gặp lỗi tạm thời (429, 5xx, timeout, JSON hỏng) sau max_retries lần.
            requests.HTTPError: Với lỗi không thể thử lại (400, 401, 403...).
        """
        return self._request_with_retry("GET", path, params)  # type: ignore[return-value]

    def post_json(self, path: str, params: dict[str, Any], body: Any) -> list[Any] | None:
        """Gọi POST tới S2 và trả JSON đã giải mã (thường là list kết quả batch).

        Args:
            path: Đường dẫn sau base_url, ví dụ "/paper/batch".
            params: Tham số trên URL (ví dụ {"fields": "..."}).
            body: Dict sẽ được serialize thành JSON body.

        Returns:
            List JSON, hoặc None khi HTTP 404.

        Raises:
            S2Error: Khi vẫn gặp lỗi tạm thời sau max_retries lần.
            requests.HTTPError: Với lỗi không thể thử lại.
        """
        return self._request_with_retry("POST", path, params, json_body=body)  # type: ignore[return-value]
