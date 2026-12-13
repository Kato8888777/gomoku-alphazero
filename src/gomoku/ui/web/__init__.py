"""即時訓練監控與人機對弈網頁套件。"""

from gomoku.ui.web.play_server import WebPlayServer, WebPlaySession
from gomoku.ui.web.server import WebDashboardServer

__all__ = ["WebDashboardServer", "WebPlayServer", "WebPlaySession"]
