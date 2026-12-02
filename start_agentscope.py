# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""AgentScope 2.0.12 standalone service launcher (local dev).

Storage: SQLite (aiosqlite) at ./agentscope_data/agentscope.db
Message bus: in-memory (single-process)
Workspaces: local directories under ./agentscope_data/workspaces
"""
import os

import uvicorn

from agentscope.app import create_app
from agentscope.app.storage._sql import AsyncSQLAlchemyStorage
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.workspace_manager import LocalWorkspaceManager

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentscope_data")
os.makedirs(os.path.join(BASE_DIR, "workspaces"), exist_ok=True)

app = create_app(
    storage=AsyncSQLAlchemyStorage(
        "sqlite+aiosqlite:///" + os.path.join(BASE_DIR, "agentscope.db").replace("\\", "/"),
    ),
    message_bus=InMemoryMessageBus(),
    workspace_manager=LocalWorkspaceManager(
        basedir=os.path.join(BASE_DIR, "workspaces"),
    ),
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
