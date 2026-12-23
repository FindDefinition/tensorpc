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

"""Outbound AppEvent sinks for FlowApp send-loop.

Dock apps use MasterRelaySink (gRPC stream to Flow.put_app_event).
Standalone / SingleApp uses LocalWsQueueSink (in-process queue drained
by websocket app_event).
"""

from __future__ import annotations

import abc
import traceback
from typing import TYPE_CHECKING

from tensorpc.dock.core.component import AppEvent, AppEventType

if TYPE_CHECKING:
    from tensorpc.dock.serv.flowapp import FlowApp

# Master intercepts these in Flow.put_app_event and does not forward them
# to the browser. Local WS must strip them the same way.
_MASTER_ONLY_APP_EVENT_TYPES = frozenset({
    AppEventType.ScheduleNext,
    AppEventType.UISaveStateEvent,
    AppEventType.Notify,
})


def frontend_app_event(ev: AppEvent) -> AppEvent | None:
    """Drop master-only types. Returns None if nothing remains for the FE."""
    new_t2e = [(k, v) for k, v in ev.type_event_tuple
               if k not in _MASTER_ONLY_APP_EVENT_TYPES]
    if not new_t2e:
        return None
    return AppEvent(ev.uid, new_t2e, event_id=ev.event_id)


class AppEventSink(abc.ABC):
    """Destination for outbound AppEvents from FlowApp."""

    @abc.abstractmethod
    async def run(self) -> None:
        ...


class MasterRelaySink(AppEventSink):
    """Dock path: gRPC stream to Flow.put_app_event."""

    def __init__(self, flowapp: FlowApp) -> None:
        self._flowapp = flowapp

    async def run(self) -> None:
        await self._flowapp._send_loop_v2()


class LocalWsQueueSink(AppEventSink):
    """Standalone path: put FE-facing events on an in-process queue."""

    def __init__(self, flowapp: FlowApp) -> None:
        self._flowapp = flowapp

    async def run(self) -> None:
        flowapp = self._flowapp
        assert flowapp._app_q is not None
        try:
            async for ev in flowapp._drain_outbound_events():
                fe_ev = frontend_app_event(ev)
                if fe_ev is not None:
                    await flowapp._app_q.put(fe_ev)
                await flowapp._finish_outbound_event(ev)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            flowapp._send_loop_task = None
