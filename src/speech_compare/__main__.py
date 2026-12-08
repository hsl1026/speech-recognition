"""python -m speech_compare 入口。"""

from __future__ import annotations

import argparse
import logging

from .core.config import Settings
from .web.app import create_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="语音识别对比 demo")
    parser.add_argument("--host", default=None, help="监听地址（默认取 SPEECH_HOST）")
    parser.add_argument("--port", type=int, default=None, help="端口（默认取 SPEECH_PORT）")
    parser.add_argument("--debug", action="store_true", help="开启 Flask 调试模式")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()
    host = args.host or settings.host
    port = args.port or settings.port
    app = create_app(settings)

    print(f"\n  语音识别对比 demo 已启动： http://{host}:{port}\n")
    app.run(host=host, port=port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
