"""對弈與即時訓練監控介面層（CLI + 即時網頁儀表板）。"""

from gomoku.ui.cli import CLIPlayerApp
from gomoku.ui.monitor import TrainingMonitor
from gomoku.ui.web.server import WebDashboardServer

__all__ = ["CLIPlayerApp", "TrainingMonitor", "WebDashboardServer"]
