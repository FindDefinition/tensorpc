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

"""Serve one TensorPC App without dock/flow/SSH.

Examples::

    python -m tensorpc.dock.serve_app pkg.mod::App
    python -m tensorpc.dock.serve_app /path/to/app.py::App --http_port=8181
    python -m tensorpc.dock.serve_app !./app.py::App --port=8180 --http_port=8181
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fire
from typing_extensions import Literal

from tensorpc.constants import TENSORPC_PORT_MAX_TRY
from tensorpc.core.constants import (
    TENSORPC_HTTP_FILE_GET_METADATA_SINGLEAPP, TENSORPC_HTTP_FILE_GET_SINGLEAPP,
    TENSORPC_SINGLE_APP_SERVICE)
from tensorpc.core.server_core import ServeOptions
from tensorpc.dock.serv.singleapp import normalize_app_module_id
from tensorpc.serve.__main__ import (_build_service_def, _dispatch_serve,
                                     _resolve_port_and_dist_meta)

_DEFAULT_GRPC_PORT = 8180
_DEFAULT_HTTP_PORT = 8181


def _parse_config_json(config_json: str | dict[str, Any] | None) -> dict[str, Any]:
    if config_json is None or config_json == "":
        return {}
    if isinstance(config_json, dict):
        return config_json
    data = json.loads(config_json)
    if not isinstance(data, dict):
        raise ValueError("config_json must be a JSON object")
    return data

def serve_app(module_id: str,
              /,
              port: str | int | tuple = _DEFAULT_GRPC_PORT,
              http_port: int = _DEFAULT_HTTP_PORT,
              distributed_mode: Literal['torch_gloo', 'torch_nccl',
                                        'torch_gloo_nccl',
                                        'none'] = "none",
              app_init_kwargs_json: str | dict[str, Any] | None = None,
              **app_init_kwargs: Any):
    module_id = normalize_app_module_id(module_id)
    app_cfg = _parse_config_json(app_init_kwargs_json)
    app_cfg.update(app_init_kwargs)
    serv_config_json = {
        TENSORPC_SINGLE_APP_SERVICE: {
            "module_name": module_id,
            "config": app_cfg,
            "init_code": "",
        }
    }
    port, dist_meta = _resolve_port_and_dist_meta(port, distributed_mode)
    service_def = _build_service_def(
        (TENSORPC_SINGLE_APP_SERVICE,),
        None,
        serv_config_json=serv_config_json,
    )
    options = ServeOptions(
        port=port,
        http_port=http_port,
        dist_meta=dist_meta,
        http_file_get_key=TENSORPC_HTTP_FILE_GET_SINGLEAPP,
        http_file_metadata_key=TENSORPC_HTTP_FILE_GET_METADATA_SINGLEAPP,
    )
    return _dispatch_serve(service_def, options)


if __name__ == "__main__":
    fire.Fire(serve_app)
