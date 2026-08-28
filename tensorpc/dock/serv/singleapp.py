# Copyright 2024 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One-process TensorPC app server for a single-app frontend.

Service key: tensorpc.dock.serv.singleapp::SingleApp

FE-facing methods keep Flow argument shapes (graph_id / node_id ignored)
so AppNode can be reused. Identity is fixed: single@app.

Start::

    python -m tensorpc.dock.serve_app pkg.mod::App --http_port=8181 --port=8180
    python -m tensorpc.dock.serve_app /path/to/app.py::App --http_port=8181
"""

from typing import Any

import socket

from tensorpc.core import marker, prim
from tensorpc.dock.constants import (TENSORPC_SINGLE_APP_DEVFLOW_GH_PAGES,
                                     TENSORPC_SINGLE_APP_DEVFLOW_LOCAL)
from tensorpc.core.defs import File
from tensorpc.dock.core.component import AppEventType, FrontendEventType, UIEvent
from tensorpc.dock.loggers import APP_SERV_LOGGER
from tensorpc.dock.serv.flowapp import FlowApp
from tensorpc.utils.wait_tools import get_all_ip_addresses, get_primary_ip


def normalize_app_module_id(module_id: str) -> str:
    """Accept installed ids and filesystem paths.

    ``pkg.mod::App`` is unchanged.
    ``!/path/to/app.py::App`` is the DynamicClass path form.
    ``/path/to/app.py::App`` (no bang) is rewritten to the bang form.
    """
    module_id = module_id.strip()
    if not module_id:
        raise ValueError("MODULE_ID is empty")
    if module_id.startswith("!"):
        return module_id
    head = module_id.split("::", 1)[0]
    if _looks_like_file_module_path(head):
        return "!" + module_id
    return module_id


def _looks_like_file_module_path(head: str) -> bool:
    if head.endswith(".py"):
        return True
    if head.startswith("/") or head.startswith("./") or head.startswith("../"):
        return True
    if "/" in head or "\\" in head:
        return True
    # Windows drive: C:\... or C:/...
    if len(head) >= 3 and head[1] == ":" and head[0].isalpha() and head[2] in "/\\":
        return True
    return False


def _is_private_ipv4(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    if a == 10:
        return True
    if a == 192 and b == 168:
        return True
    if a == 172 and 16 <= b <= 31:
        return True
    return False


def guess_lan_ipv4() -> str:
    primary = get_primary_ip()
    if _is_private_ipv4(primary):
        return primary
    for _iface, addr in get_all_ip_addresses(socket.AF_INET):
        if _is_private_ipv4(addr):
            return addr
    if primary and primary != "127.0.0.1":
        return primary
    return "127.0.0.1"


def dump_single_app_frontend_urls(http_port: int) -> None:
    """Print local Vite + GitHub Pages URLs for this process's websocket."""
    lan_ip = guess_lan_ipv4()
    local_ws = f"ws://localhost:{http_port}"
    lan_ws = f"ws://{lan_ip}:{http_port}"
    local_fe = TENSORPC_SINGLE_APP_DEVFLOW_LOCAL
    gh_fe = TENSORPC_SINGLE_APP_DEVFLOW_GH_PAGES
    lines = [
        "Single-app frontend URLs (ws -> this process):",
        f"  [local Vite, this machine]     {local_fe}/app?ws={local_ws}",
        f"  [local Vite, LAN IP]           {local_fe}/app?ws={lan_ws}",
        f"  [GitHub Pages, this machine]   {gh_fe}/app?ws={local_ws}",
        f"  [GitHub Pages, LAN IP]         {gh_fe}/app?ws={lan_ws}",
    ]
    print("\n".join(lines), flush=True)


class SingleApp(FlowApp):
    """In-process FlowApp that talks to the browser over local WS.

    No SSH, no Flow graph, no app storage. Layout is created on init;
    Layout is created on init; the frontend hydrates via
    queue_app_state_update / app_event / run_ui_event.
    """

    def __init__(self,
                 module_name: str,
                 config: dict[str, Any] | None = None,
                 init_code: str = "") -> None:
        super().__init__(
            normalize_app_module_id(module_name),
            config if config is not None else {},
            standalone=True,
            init_code=init_code,
        )

    @marker.mark_server_event(event_type=marker.ServiceEventType.Init)
    async def init(self):
        await super().init()
        http_port = prim.get_server_http_port()
        if http_port >= 0:
            dump_single_app_frontend_urls(http_port)

    async def query_app_state(self,
                              graph_id: str = "",
                              node_id: str = "",
                              editor_only: bool = False):
        # graph_id / node_id kept for AppNode compatibility; one app per process.
        if not self.app._flowapp_is_inited:
            return None
        return await self.get_layout(editor_only)

    async def queue_app_state_update(self,
                                     graph_id: str = "",
                                     node_id: str = ""):
        await super().queue_app_state_update(graph_id, node_id)

    async def run_ui_event(self,
                           graph_id: str,
                           node_id: str,
                           ui_ev_dict: dict[str, Any],
                           is_sync: bool = False):
        try:
            return await self.run_single_event(AppEventType.UIEvent.value,
                                               ui_ev_dict, is_sync)
        except Exception as e:
            APP_SERV_LOGGER.error("run_ui_event %s failed: %s", ui_ev_dict, e)
            raise

    async def run_app_file_event(self, file: File):
        data = file.data
        ev = UIEvent(
            {data["comp_uid"]: (FrontendEventType.FileDrop.value, file)})
        return await self.run_single_event(AppEventType.UIEvent.value,
                                           ev.to_dict(), True)

    async def app_get_file(self,
                           node_uid: str,
                           file_key: str,
                           offset: int,
                           count: int | None,
                           comp_uid: str | None = None):
        async for x in self.get_file(file_key, offset, count, comp_uid=comp_uid):
            yield x

    async def app_get_file_metadata(self,
                                    node_uid: str,
                                    file_key: str,
                                    comp_uid: str | None = None):
        return await self.get_file_metadata(file_key, comp_uid=comp_uid)

    @marker.mark_websocket_event
    async def app_event(self):
        assert self._app_q is not None
        appev = await self._app_q.get()
        return prim.DynamicEvent(appev.get_event_uid(), appev.to_dict())
