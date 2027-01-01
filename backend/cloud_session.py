"""Single-operator access for a temporary HTTPS session inside Modal."""
from hashlib import sha256
from hmac import compare_digest
import secrets
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse


class CloudSession:
    def __init__(self, app, url, password_hash):
        self.app = app
        self.host = urlsplit(url).netloc
        self.origin = "https://" + self.host
        self.password_hash = password_hash
        self.cookie = "__Host-crowdguard=" + secrets.token_urlsafe(32)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        path = scope["path"]
        ws = scope["type"] == "websocket"
        origins = headers.getlist("origin")
        safe = (headers.getlist("host") == [self.host]
                and (origins == [self.origin] or (not origins and scope.get("method") in ("GET", "HEAD")))
                and headers.get("sec-fetch-site") != "cross-site")
        authenticated = any(compare_digest(item.strip().encode(), self.cookie.encode())
                            for line in headers.getlist("cookie") for item in line.split(";"))
        blocked = path.rstrip("/") in {"/api/vision/" + route for route in
                                      ("start", "scan-video", "pick-files", "pick-folder")}
        if safe and authenticated and not blocked and not path.startswith("/ingest/"):
            return await self.app({**scope, "crowdguard_authenticated_session": True}, receive, send)
        if ws:
            return await send({"type": "websocket.close", "code": 1008})
        response = PlainTextResponse("Access denied", status_code=403)
        if safe and path == "/" and scope["method"] == "GET":
            response = HTMLResponse(
                '<meta name="viewport" content="width=device-width,initial-scale=1"><title>CrowdGuard</title>'
                '<style>body{background:#081420;color:#effaff;font:16px system-ui;display:grid;place-items:center;min-height:90vh}'
                'form{width:min(80vw,320px);padding:32px;border:1px solid #254259;border-radius:16px;background:#102232}'
                'input,button{width:100%;padding:12px;border-radius:7px;border:0;margin-top:12px;box-sizing:border-box}'
                'button{background:#52e1dd;color:#081420;font-weight:bold;cursor:pointer}</style>'
                '<form method="post" enctype="text/plain"><h1>CrowdGuard</h1>'
                '<label>Dashboard password <input type="password" name="key" autocomplete="current-password" required></label>'
                '<button>Open dashboard</button></form>',
                headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"})
        elif safe and path == "/" and scope["method"] == "POST":
            body = b""
            while len(body) <= 256:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return
                body += event.get("body", b"")
                if not event.get("more_body"):
                    if len(body) <= 256 and compare_digest(sha256(body.strip().removeprefix(b"key=")).digest(),
                                                          self.password_hash):
                        response = RedirectResponse("/", status_code=303)
                        response.headers["Set-Cookie"] = self.cookie + "; Secure; HttpOnly; SameSite=Strict; Path=/"
                    break
        response.headers["Cache-Control"] = "no-store"
        await response(scope, receive, send)
