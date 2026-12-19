"""Desktop app: a native window around the local UI. Reuses a running `suhaanify serve`
if there is one, otherwise starts the server inside this process."""
from __future__ import annotations

import threading
import time
import webbrowser

from .cli import PORT, URL, server_up


def _start_server_thread():
    from .server import serve
    t = threading.Thread(target=serve, args=(PORT,), daemon=True)
    t.start()
    for _ in range(100):
        if server_up():
            return True
        time.sleep(0.1)
    return server_up()


def launch():
    if not server_up():
        _start_server_thread()
    try:
        import webview  # pywebview: native WKWebView window
    except ImportError:
        webbrowser.open(URL)
        print(f"Opened {URL} in your browser (install pywebview for a native window). Ctrl+C to quit.")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return 0
    webview.create_window("Suhaanify", URL, width=1180, height=760, min_size=(720, 560))
    webview.start()
    return 0
