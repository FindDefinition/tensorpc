import arraybuf_pb2 as _arraybuf_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class EncodeMethod(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    Unknown: _ClassVar[EncodeMethod]
    Json: _ClassVar[EncodeMethod]
    Pickle: _ClassVar[EncodeMethod]
    MessagePack: _ClassVar[EncodeMethod]
    JsonArray: _ClassVar[EncodeMethod]
    PickleArray: _ClassVar[EncodeMethod]
    MessagePackArray: _ClassVar[EncodeMethod]
    NoArrayMask: _ClassVar[EncodeMethod]
    ArrayMask: _ClassVar[EncodeMethod]
    Mask: _ClassVar[EncodeMethod]
Unknown: EncodeMethod
Json: EncodeMethod
Pickle: EncodeMethod
MessagePack: EncodeMethod
JsonArray: EncodeMethod
PickleArray: EncodeMethod
MessagePackArray: EncodeMethod
NoArrayMask: EncodeMethod
ArrayMask: EncodeMethod
Mask: EncodeMethod

class SimpleReply(_message.Message):
    __slots__ = ("data", "exception")
    DATA_FIELD_NUMBER: _ClassVar[int]
    EXCEPTION_FIELD_NUMBER: _ClassVar[int]
    data: str
    exception: str
    def __init__(self, data: str | None = ..., exception: str | None = ...) -> None: ...

class RemoteCallRequest(_message.Message):
    __slots__ = ("arrays", "block_id", "flags", "callback", "service_key")
    ARRAYS_FIELD_NUMBER: _ClassVar[int]
    BLOCK_ID_FIELD_NUMBER: _ClassVar[int]
    FLAGS_FIELD_NUMBER: _ClassVar[int]
    CALLBACK_FIELD_NUMBER: _ClassVar[int]
    SERVICE_KEY_FIELD_NUMBER: _ClassVar[int]
    arrays: _containers.RepeatedCompositeFieldContainer[_arraybuf_pb2.ndarray]
    block_id: int
    flags: int
    callback: str
    service_key: str
    def __init__(self, arrays: _Iterable[_arraybuf_pb2.ndarray | _Mapping] | None = ..., block_id: int | None = ..., flags: int | None = ..., callback: str | None = ..., service_key: str | None = ...) -> None: ...

class RemoteJsonCallRequest(_message.Message):
    __slots__ = ("arrays", "flags", "data", "service_key", "callback")
    ARRAYS_FIELD_NUMBER: _ClassVar[int]
    FLAGS_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    SERVICE_KEY_FIELD_NUMBER: _ClassVar[int]
    CALLBACK_FIELD_NUMBER: _ClassVar[int]
    arrays: _containers.RepeatedCompositeFieldContainer[_arraybuf_pb2.ndarray]
    flags: int
    data: str
    service_key: str
    callback: str
    def __init__(self, arrays: _Iterable[_arraybuf_pb2.ndarray | _Mapping] | None = ..., flags: int | None = ..., data: str | None = ..., service_key: str | None = ..., callback: str | None = ...) -> None: ...

class RemoteCallReply(_message.Message):
    __slots__ = ("arrays", "block_id", "flags", "exception")
    ARRAYS_FIELD_NUMBER: _ClassVar[int]
    BLOCK_ID_FIELD_NUMBER: _ClassVar[int]
    FLAGS_FIELD_NUMBER: _ClassVar[int]
    EXCEPTION_FIELD_NUMBER: _ClassVar[int]
    arrays: _containers.RepeatedCompositeFieldContainer[_arraybuf_pb2.ndarray]
    block_id: int
    flags: int
    exception: str
    def __init__(self, arrays: _Iterable[_arraybuf_pb2.ndarray | _Mapping] | None = ..., block_id: int | None = ..., flags: int | None = ..., exception: str | None = ...) -> None: ...

class RemoteJsonCallReply(_message.Message):
    __slots__ = ("arrays", "data", "flags", "exception")
    ARRAYS_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    FLAGS_FIELD_NUMBER: _ClassVar[int]
    EXCEPTION_FIELD_NUMBER: _ClassVar[int]
    arrays: _containers.RepeatedCompositeFieldContainer[_arraybuf_pb2.ndarray]
    data: str
    flags: int
    exception: str
    def __init__(self, arrays: _Iterable[_arraybuf_pb2.ndarray | _Mapping] | None = ..., data: str | None = ..., flags: int | None = ..., exception: str | None = ...) -> None: ...

class RemoteCallStream(_message.Message):
    __slots__ = ("num_chunk", "chunk_id", "num_args", "arg_id", "flags", "dtype", "chunked_data", "func_key", "shape", "exception")
    NUM_CHUNK_FIELD_NUMBER: _ClassVar[int]
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    NUM_ARGS_FIELD_NUMBER: _ClassVar[int]
    ARG_ID_FIELD_NUMBER: _ClassVar[int]
    FLAGS_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    CHUNKED_DATA_FIELD_NUMBER: _ClassVar[int]
    FUNC_KEY_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    EXCEPTION_FIELD_NUMBER: _ClassVar[int]
    num_chunk: int
    chunk_id: int
    num_args: int
    arg_id: int
    flags: int
    dtype: _arraybuf_pb2.dtype
    chunked_data: bytes
    func_key: str
    shape: _containers.RepeatedScalarFieldContainer[int]
    exception: str
    def __init__(self, num_chunk: int | None = ..., chunk_id: int | None = ..., num_args: int | None = ..., arg_id: int | None = ..., flags: int | None = ..., dtype: _arraybuf_pb2.dtype | _Mapping | None = ..., chunked_data: bytes | None = ..., func_key: str | None = ..., shape: _Iterable[int] | None = ..., exception: str | None = ...) -> None: ...

class HealthCheckRequest(_message.Message):
    __slots__ = ("service",)
    SERVICE_FIELD_NUMBER: _ClassVar[int]
    service: str
    def __init__(self, service: str | None = ...) -> None: ...

class HealthCheckReply(_message.Message):
    __slots__ = ("data",)
    DATA_FIELD_NUMBER: _ClassVar[int]
    data: str
    def __init__(self, data: str | None = ...) -> None: ...

class HelloRequest(_message.Message):
    __slots__ = ("data",)
    DATA_FIELD_NUMBER: _ClassVar[int]
    data: str
    def __init__(self, data: str | None = ...) -> None: ...

class HelloReply(_message.Message):
    __slots__ = ("data",)
    DATA_FIELD_NUMBER: _ClassVar[int]
    data: str
    def __init__(self, data: str | None = ...) -> None: ...
