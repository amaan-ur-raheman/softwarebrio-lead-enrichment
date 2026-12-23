import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lead_enricher import crawler
from lead_enricher.config import Settings

FILLER = "<p>" + "Acme builds rockets for hobbyists. " * 12 + "</p>"

PAGES: dict[str, tuple[int, str]] = {
    "/": (
        200,
        f"""<title>Acme</title><nav><a href="/about?utm_source=nav">About</a>
        <a href="/contact">Contact</a><a href="/secret">Team</a><a href="/humans">Our people</a>
        <a href="https://elsewhere.test/team">Partner</a></nav><main>{FILLER}</main>
        <footer><a href="mailto:hello@acme.test">Email</a></footer>""",
    ),
    # Content exists only after JavaScript runs.
    "/about": (
        200,
        """<title>About</title><div id="app"></div><script>setTimeout(() => {
        document.getElementById('app').innerHTML = '<h1>Team</h1>' +
        '<p>Wile Coyote, Chief Executive Officer</p>' + '<p>We build rockets. </p>'.repeat(30) +
        '<a rel="next" href="/about?page=2">Next</a>'}, 700)</script>""",
    ),
    "/about?page=2": (200, f"<title>About 2</title><p>Road Runner, CTO</p>{FILLER}"),
    "/flaky": (200, f"<title>Acme</title>{FILLER}"),
    "/humans": (200, f"<title>Humans</title><p>Bugs Bunny, COO</p>{FILLER}"),
    "/contact": (403, "<title>Just a moment...</title><p>Checking your browser</p>"),
    "/frozen": (200, "<title>Frozen</title><script>setTimeout(()=>{while(1){}},50)</script>"),
    "/robots.txt": (200, "User-agent: *\nDisallow: /secret\n"),
}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.server.hits.append(self.path)  # type: ignore[attr-defined]
        if self.path == "/pricing":  # hangs
            time.sleep(4)
        if self.path == "/flaky" and self.server.hits.count("/flaky") < 3:  # type: ignore[attr-defined]
            self.send_error(503)
            return
        if self.path == "/to-flaky":
            self.send_response(302)
            self.send_header("Location", "/flaky")
            self.end_headers()
            return
        if self.path == "/company":
            self.send_response(302)
            self.send_header("Location", "/about")
            self.end_headers()
            return
        status, body = PAGES.get(self.path, (404, "<title>Missing</title><p>Nope</p>"))
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args: object) -> None:
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.hits: list[str] = []
        self.url = f"http://127.0.0.1:{self.server_port}"

    def handle_error(self, request: object, client_address: object) -> None:
        pass  # the browser aborting a hung request is expected


@pytest.fixture
def site_server() -> Iterator[_Server]:
    server = _Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture(autouse=True)
def short_delays(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(crawler, "_RETRY_DELAY_S", 0.1)
    monkeypatch.setattr(crawler, "_RENDER_TIMEOUT_S", 5)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        groq_api_key="test",
        tavily_api_key="test",
        page_timeout_s=1.5,
        allow_private_hosts=True,
    )
