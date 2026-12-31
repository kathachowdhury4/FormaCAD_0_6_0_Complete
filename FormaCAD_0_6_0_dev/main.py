"""Standalone product launcher; the product ID is fixed at distribution build."""

import argparse
import json
import logging
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
import uvicorn
from workbench.api import application
from workbench.licensing import commercial_guard

PRODUCT = "cad"


def open_when_ready(port):
    """Open the browser as soon as the service answers; give up after a minute."""
    address = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(f"{address}/api/product", timeout=2)
        except OSError:
            time.sleep(0.5)
        else:
            webbrowser.open(address)
            return


def main():
    p = argparse.ArgumentParser(description=f"Forma {PRODUCT.upper()}")
    p.add_argument("--port", type=int, default=8765 if PRODUCT == "cad" else 8766)
    p.add_argument("--open", action="store_true", help="Open the screen in the browser")
    p.add_argument("--commercial", action="store_true")
    p.add_argument("--evaluate", type=Path, help="Evaluate an input project JSON offline")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if a.commercial:
        commercial_guard(PRODUCT)
    if a.evaluate:
        from workbench.core import clean

        doc = json.loads(a.evaluate.read_text())
        if PRODUCT == "cad":
            from workbench.cad import evaluate
        else:
            from workbench.cam import path_plan as evaluate
        print(json.dumps(clean(evaluate(doc)), allow_nan=False))
    else:
        if a.open:
            threading.Thread(target=open_when_ready, args=(a.port,), daemon=True).start()
        uvicorn.run(application(PRODUCT), host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
