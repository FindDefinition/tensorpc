TENSORPC_API_FILE_DOWNLOAD = "/api/rpc_file_download/{key}"
TENSORPC_API_FILE_UPLOAD = "/api/rpc_file"
TENSORPC_FETCH_STATUS = "/api/fetch_status"

# HTTP /api/rpc_file_download dispatches to these RPCs. Dock default is Flow
# (master relays to the app process). Override via ServeOptions
# http_file_get_key / http_file_metadata_key.
TENSORPC_HTTP_FILE_GET_DEFAULT = "tensorpc.dock.serv.core::Flow.app_get_file"
TENSORPC_HTTP_FILE_GET_METADATA_DEFAULT = (
    "tensorpc.dock.serv.core::Flow.app_get_file_metadata")
TENSORPC_SINGLE_APP_SERVICE = "tensorpc.dock.serv.singleapp::SingleApp"
TENSORPC_HTTP_FILE_GET_SINGLEAPP = (
    "tensorpc.dock.serv.singleapp::SingleApp.app_get_file")
TENSORPC_HTTP_FILE_GET_METADATA_SINGLEAPP = (
    "tensorpc.dock.serv.singleapp::SingleApp.app_get_file_metadata")
