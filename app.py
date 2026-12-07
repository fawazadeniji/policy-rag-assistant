from __future__ import annotations

from policy_rag.ui import build_demo, launch_ui

demo = build_demo()

if __name__ == "__main__":
    launch_ui(demo)
