"""不安装也能跑：python run.py

等价于 `python -m speech_compare`，只是把 src/ 加进模块搜索路径。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from speech_compare.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
