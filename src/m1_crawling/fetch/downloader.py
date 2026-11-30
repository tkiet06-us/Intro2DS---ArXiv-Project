"""Tải lịch sự từ ``export.arxiv.org`` (tách khỏi ``crawler.py`` trong đợt tối ưu M1).

Nguyên tắc không đổi so với trước:
    - CHỈ ``export.arxiv.org``; redirect sang host khác bị từ chối.
    - Tối đa MỘT request đang chạy tại mọi thời điểm (``threading.Lock`` bao cả lúc gửi lẫn lúc
      đọc body). Hai lần GỬI request cách nhau tối thiểu 3 giây: thời gian truyền được tính vào
      3 giây đó, và request sau chỉ được gửi khi request trước đã đóng xong.
    - HTTP 403 thì dừng ngay (``CrawlBlockedError``); 429/5xx tôn trọng ``Retry-After``.

Điểm mới:
    - ``PoliteFetcher.download(url, dest)`` ghi từng khối 64 KB thẳng xuống file ``.part`` rồi đổi
      tên thành ``dest``, không giữ cả gói trong RAM. Đứt giữa chừng thì tải tiếp bằng ``Range``
      tính theo kích thước file ``.part``, nên tiếp tục được cả sau khi tiến trình bị tắt.
    - Version chỉ có PDF (``Content-Type: application/pdf``) thì đóng kết nối ngay sau header,
      không tải body (chỉ ở ``download``; ``get`` vẫn trả đủ body).
    - Mỗi lần thử được ghi lại (``attempt_log``), kèm tổng thời gian ngủ và thời gian truyền.

``get(url)`` (trả bytes) được giữ cho các lời gọi nhỏ như arXiv API.
"""

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

from src.common.utils_io import write_json
from src.m1_crawling.fetch.limits import MAX_DOWNLOAD_BYTES
from src.m1_crawling.fetch.models import (
    ALLOWED_HOST,
    CHUNK_BYTES,
    DEFAULT_TIMEOUT,
    MAX_REDIRECTS,
    MIN_DELAY_S,
    PDF_CONTENT_TYPE,
    REDIRECT_CODES,
    RETRY_BACKOFF_S,
    CrawlBlockedError,
    FetchError,
    FetchResult,
    ForbiddenRedirectError,
    TooLargeError,
    meta_path,
    part_path,
)
from src.m1_crawling.fetch.sinks import Attempt, FileSink, MemorySink, Telemetry

logger = logging.getLogger(__name__)


class PoliteFetcher:
    """Tải URL tuần tự với delay tối thiểu giữa các request, đúng quy định arXiv.

    An toàn khi nhiều luồng dùng chung: một ``threading.Lock`` bao trọn mỗi lần thử (chờ đến
    lượt, gửi request, đọc body, đóng kết nối), nên không bao giờ có hai request cùng mở và
    khoảng cách giữa hai lần GỬI luôn >= ``delay``. Request tải lâu hơn ``delay`` thì request sau
    được gửi ngay khi nó đóng xong. Quy tắc này áp dụng cho cả lần thử lại, tải tiếp bằng
    ``Range`` và bước redirect.
    """

    def __init__(
        self,
        user_agent: str,
        delay: float = MIN_DELAY_S,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        backoff: tuple[float, ...] = RETRY_BACKOFF_S,
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    ) -> None:
        """Khởi tạo.

        Args:
            user_agent: Chuỗi User-Agent mô tả dự án và email liên hệ.
            delay: Giây tối thiểu giữa hai lần gửi request.
            session: Phiên HTTP (mặc định tạo mới; tests truyền bản giả). Dùng MỘT kết nối.
            sleep: Hàm ngủ (tests thay bằng bản giả).
            clock: Đồng hồ đơn điệu (tests thay bằng bản giả).
            backoff: Số giây chờ trước mỗi lần thử lại.
            timeout: (timeout kết nối, timeout đọc) tính bằng giây.

        Raises:
            ValueError: Khi ``delay`` nhỏ hơn 3 giây (vi phạm quy định arXiv).
        """
        if delay < MIN_DELAY_S:
            raise ValueError(f"delay phai >= {MIN_DELAY_S} giay (quy dinh arXiv), nhan {delay}")
        self.delay = delay
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self._sleep = sleep
        self._clock = clock
        self._backoff = backoff
        self._timeout = timeout
        self._last_sent: float | None = None  # thời điểm GỬI request gần nhất
        self._lock = threading.Lock()

    def note_external_request(self) -> None:
        """Báo rằng vừa có request tới arXiv do chương trình KHÁC gửi (ví dụ ``discovery.py``).

        Request đầu tiên của bộ tải này sẽ chờ đủ ``delay`` kể từ thời điểm gọi hàm, để khoảng
        cách 3 giây đúng cho cả hệ thống chứ không chỉ trong nội bộ bộ tải.
        """
        with self._lock:
            self._last_sent = self._clock()

    def _wait_turn(self, telemetry: Telemetry | None = None) -> None:
        """Ngủ cho đủ ``delay`` giây kể từ lúc request trước được gửi đi."""
        if self._last_sent is None:
            return
        remaining = self.delay - (self._clock() - self._last_sent)
        if remaining > 0:
            self._sleep(remaining)
            if telemetry is not None:
                telemetry.wait_seconds += remaining

    def _request(
        self, url: str, headers: dict | None = None, telemetry: Telemetry | None = None
    ) -> requests.Response:
        """Gửi GET, KHÔNG để ``requests`` tự đi theo redirect.

        Nếu ``export.arxiv.org`` chuyển hướng sang ``arxiv.org`` thì tự động đi theo sẽ vi phạm
        quy định (bị khóa IP). Ở đây chỉ đi theo redirect khi đích vẫn là ``export.arxiv.org``
        (https); mỗi bước nhảy cũng chờ đủ ``delay`` như một request mới.

        Raises:
            ForbiddenRedirectError: Khi đích redirect nằm ngoài ``export.arxiv.org``.
            FetchError: Khi vượt ``MAX_REDIRECTS`` bước nhảy.
        """
        current = url
        for hop in range(MAX_REDIRECTS + 1):
            if hop:
                self._wait_turn(telemetry)
            self._last_sent = self._clock()
            response = self.session.get(
                current, headers=headers, stream=True, timeout=self._timeout, allow_redirects=False
            )
            if response.status_code not in REDIRECT_CODES:
                return response
            location = response.headers.get("Location", "")
            response.close()
            target = urljoin(current, location) if location else ""
            parsed = urlparse(target)
            if parsed.hostname != ALLOWED_HOST or parsed.scheme != "https":
                raise ForbiddenRedirectError(
                    f"redirect sang {target or '(thieu Location)'}, chi duoc dung {ALLOWED_HOST}"
                )
            current = target
        raise FetchError(f"qua {MAX_REDIRECTS} lan redirect: {url}")

    def _attempt(
        self,
        url: str,
        sink: "MemorySink | FileSink",
        telemetry: Telemetry,
        skip_pdf_body: bool,
    ) -> Attempt:
        """Gửi MỘT request (gọi khi đang giữ khóa) và đọc body vào ``sink``.

        Returns:
            ``Attempt`` có ``done`` nếu xong; ngược lại mô tả lỗi tạm thời để vòng ngoài thử lại.

        Raises:
            CrawlBlockedError: HTTP 403.
            FetchError: Lỗi không nên thử lại (mã HTTP lạ, redirect bị cấm, quá lớn).
        """
        have = sink.size()
        headers = {"Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        response = self._request(url, headers, telemetry)
        try:
            status = response.status_code
            content_type = response.headers.get("Content-Type")
            if status == 403:
                raise CrawlBlockedError(f"HTTP 403 khi tai {url}")
            if status in (404, 410):
                sink.reset()
                return Attempt(done=FetchResult(status, b"", None, 0, 0.0))
            if status == 416 and have:
                # File .part dài hơn/bằng file thật (hoặc server đổi nội dung): bỏ, tải lại từ đầu.
                sink.reset()
                return Attempt(error="HTTP 416 (Range khong hop le, tai lai tu dau)")
            if status not in (200, 206):
                if status == 429 or status >= 500:
                    header = str(response.headers.get("Retry-After", ""))
                    return Attempt(
                        error=f"HTTP {status}",
                        retry_after=float(header) if header.isdigit() else None,
                    )
                raise FetchError(f"HTTP {status} khi tai {url}")

            # Body đã được giải nén thì Content-Length (số byte nén) không so được.
            encoding = str(response.headers.get("Content-Encoding", "") or "identity").lower()
            is_raw = encoding == "identity"
            total: int | None = None
            if status == 200:
                length = str(response.headers.get("Content-Length", ""))
                total = int(length) if length.isdigit() and is_raw else None
                if skip_pdf_body and str(content_type or "").lower().startswith(PDF_CONTENT_TYPE):
                    # Version chỉ có PDF: không có gì để giữ lại, đóng luôn, khỏi tải body.
                    sink.reset()
                    return Attempt(
                        done=FetchResult(
                            200,
                            b"",
                            content_type,
                            0,
                            0.0,
                            content_length=int(length) if length.isdigit() else None,
                            body_skipped=True,
                        )
                    )
                sink.reset()  # server gửi lại từ đầu
            else:
                crange = str(response.headers.get("Content-Range", ""))
                if not crange.startswith(f"bytes {have}-"):
                    sink.reset()
                    raise requests.exceptions.ChunkedEncodingError("Content-Range lech")
                tail = crange.rsplit("/", 1)[-1]
                total = int(tail) if tail.isdigit() and is_raw else None
            sink.append(
                lambda: response.iter_content(chunk_size=CHUNK_BYTES),
                MAX_DOWNLOAD_BYTES,
            )
            size = sink.size()
            if total is not None and size < total:
                raise requests.exceptions.ChunkedEncodingError(f"tai thieu: {size}/{total} byte")
            return Attempt(
                done=FetchResult(200, b"", content_type, 0, 0.0, size=size, content_length=total)
            )
        finally:
            response.close()

    def _fetch(
        self,
        url: str,
        sink: "MemorySink | FileSink",
        max_total_seconds: float | None,
        skip_pdf_body: bool,
    ) -> FetchResult:
        """Vòng thử lại dùng chung cho ``get`` và ``download``.

        Chỉ bỏ cuộc khi: (a) ``len(backoff) + 1`` lần thử LIÊN TIẾP không tải thêm được byte nào,
        (b) quá ``max_total_seconds`` (None = không giới hạn), (c) vượt ``MAX_DOWNLOAD_BYTES``.
        """
        started = self._clock()
        telemetry = Telemetry()
        best = sink.size()  # số byte lớn nhất từng đạt (tính cả file .part có sẵn)
        stalls = 0  # số lần thử liên tiếp KHÔNG tiến triển
        while True:
            telemetry.attempts += 1
            before = sink.size()
            outcome = Attempt()
            with self._lock:
                self._wait_turn(telemetry)
                opened = self._clock()
                try:
                    outcome = self._attempt(url, sink, telemetry, skip_pdf_body)
                except requests.RequestException as exc:
                    outcome = Attempt(
                        error=f"{type(exc).__name__}: {str(exc)[:120]}",
                        quiet=isinstance(exc, requests.exceptions.ChunkedEncodingError),
                    )
                except TooLargeError as exc:
                    sink.reset()
                    telemetry.record("too_large", exc.downloaded, self._clock() - opened)
                    raise telemetry.attach(exc) from None
                except FetchError as exc:
                    telemetry.record(str(exc)[:160], 0, self._clock() - opened)
                    raise telemetry.attach(exc) from None
                elapsed = self._clock() - opened
            received = max(sink.size() - before, 0)
            if outcome.done is not None:
                result = outcome.done
                telemetry.record(None, result.size if result.size else received, elapsed)
                result.attempts = telemetry.attempts
                result.seconds = self._clock() - started
                result.wait_seconds = telemetry.wait_seconds
                result.transfer_seconds = telemetry.transfer_seconds
                result.attempt_log = telemetry.attempt_log
                return result
            telemetry.record(outcome.error, received, elapsed)

            # --- Lần thử thất bại: quyết định chờ bao lâu hoặc bỏ cuộc ---
            size = sink.size()
            if size > best:
                best, stalls = size, 0
                wait = 0.0
                if not outcome.quiet:
                    logger.info("Dut o %d byte, tiep tuc tu day (%s)", best, outcome.error)
            else:
                stalls += 1
                if stalls > len(self._backoff):
                    raise telemetry.attach(
                        FetchError(
                            f"{outcome.error}: {stalls} lan lien tiep khong tien trien "
                            f"({best} byte): {url}"
                        )
                    )
                wait = max(self._backoff[stalls - 1], outcome.retry_after or 0.0)
                if not outcome.quiet:
                    logger.warning(
                        "Loi tam thoi (%s), khong tien trien, thu lai sau %.0fs",
                        outcome.error,
                        wait,
                    )
            if max_total_seconds is not None and self._clock() - started + wait > max_total_seconds:
                raise telemetry.attach(
                    FetchError(f"qua {max_total_seconds:.0f}s ma chua xong ({best} byte): {url}")
                )
            if wait:
                self._sleep(wait)
                telemetry.wait_seconds += wait

    def get(self, url: str, max_total_seconds: float | None = 3600) -> FetchResult:
        """Tải một URL vào RAM và trả ``body`` (dùng cho response nhỏ như arXiv API).

        Tự tải tiếp bằng ``Range`` khi đứt giữa chừng. Mã nguồn bài báo nên dùng ``download``.

        Raises:
            CrawlBlockedError: HTTP 403.
            FetchError: Hết lượt thử, mã HTTP không thử lại được, redirect bị cấm.
            TooLargeError: Vượt ``MAX_DOWNLOAD_BYTES``.
        """
        sink = MemorySink()
        result = self._fetch(url, sink, max_total_seconds, skip_pdf_body=False)
        if result.status_code == 200:
            result.body = bytes(sink.buffer)
        return result

    def download(self, url: str, dest: Path, max_total_seconds: float | None = 3600) -> FetchResult:
        """Tải một URL thẳng xuống đĩa, không giữ body trong RAM.

        Ghi vào ``part_path(dest)``; đủ file thì ghi ``meta_path(dest)`` rồi mới đổi tên thành
        ``dest``. Vì vậy: có ``dest`` nghĩa là đã tải xong và có kèm meta. File ``.part`` còn
        lại từ lần chạy trước được tải tiếp bằng ``Range`` thay vì tải lại từ đầu. Gặp
        ``Content-Type: application/pdf`` thì đóng kết nối ngay, trả kết quả có
        ``body_skipped=True`` và KHÔNG tạo file.

        Args:
            url: Địa chỉ cần tải.
            dest: File đích (ví dụ ``<spool>/2410-13025v1.src``).
            max_total_seconds: Trần thời gian cho URL này; None là không giới hạn.

        Returns:
            ``FetchResult`` với ``path=dest`` khi có file; ``path=None`` khi 404/410 hoặc bỏ body.

        Raises:
            CrawlBlockedError: HTTP 403.
            FetchError: Hết lượt thử, mã HTTP không thử lại được, redirect bị cấm.
            TooLargeError: Vượt ``MAX_DOWNLOAD_BYTES`` (file ``.part`` đã bị xóa).
        """
        dest = Path(dest)
        part, meta = part_path(dest), meta_path(dest)
        dest.unlink(missing_ok=True)  # được gọi nghĩa là cần bản mới; không dùng lại file cũ
        result = self._fetch(url, FileSink(part), max_total_seconds, skip_pdf_body=True)
        if result.status_code != 200 or result.body_skipped:
            part.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            return result
        if not part.exists():  # body rỗng (0 byte): vẫn phải có file để bước sau phân loại
            part.parent.mkdir(parents=True, exist_ok=True)
            part.touch()
        write_json(meta, {"url": url, **result.to_meta()})
        part.replace(dest)
        result.path = dest
        return result
