# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
import os
import socket
from dataclasses import dataclass
from enum import Enum, auto
from typing import NewType, Protocol, Type, cast, runtime_checkable

from typing_extensions import Self

from cascade.shm.func import ShmInternalError

logger = logging.getLogger(__name__)

ShmKey = NewType("ShmKey", str)  # dataset name as understood by the shm clients
ShmId = NewType("ShmId", str)  # name of the underlying shared memory block
ReaderId = NewType("ReaderId", str)  # identifies one open read of a dataset
DeserFun = NewType("DeserFun", str)  # fully qualified name of a deserializer

NO_SHMID = ShmId("")
NO_READER = ReaderId("")
NO_DESER = DeserFun("")

# TODO too much manual serde... either automate it based on dataclass field inspection, or just pickle it
# (mind the server.recv/client.recv comment tho)
# Also, consider switching from GetRequest, PurgeRequest, to DatasetRequest(get|purge|...)


def ser_str(s: str) -> bytes:
    return len(s).to_bytes(4, "big") + s.encode("ascii")


def deser_str(b: memoryview) -> tuple[str, memoryview]:
    l = int.from_bytes(b[:4], "big")
    return str(cast(bytes, b[4 : 4 + l]), "ascii"), b[4 + l :]


@runtime_checkable
class Comm(Protocol):
    def ser(self) -> bytes:
        raise NotImplementedError

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        raise NotImplementedError


@dataclass(frozen=True, eq=True, slots=True)
class GetRequest:
    key: ShmKey

    def ser(self) -> bytes:
        return ser_str(self.key)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        key_, _ = deser_str(data)
        key = ShmKey(key_)
        return cls(key=key)


@dataclass(frozen=True, eq=True, slots=True)
class PurgeRequest:
    key: ShmKey

    def ser(self) -> bytes:
        return ser_str(self.key)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        key_, _ = deser_str(data)
        key = ShmKey(key_)
        return cls(key=key)


@dataclass(frozen=True, eq=True, slots=True)
class DatasetStatusRequest:
    key: ShmKey

    def ser(self) -> bytes:
        return ser_str(self.key)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        key_, _ = deser_str(data)
        key = ShmKey(key_)
        return cls(key=key)


class DatasetStatus(int, Enum):
    not_ready = auto()
    ready = auto()
    not_present = auto()


@dataclass(frozen=True, eq=True, slots=True)
class DatasetStatusResponse:
    status: DatasetStatus

    def ser(self) -> bytes:
        return self.status.value.to_bytes(4, "big")

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        status, _ = DatasetStatus(int.from_bytes(data[:4], "big")), data[4:]
        return cls(status=status)


@dataclass(frozen=True, eq=True, slots=True)
class GetResponse:
    shmid: ShmId
    l: int
    rdid: ReaderId
    error: str
    deser_fun: DeserFun

    def ser(self) -> bytes:
        return self.l.to_bytes(8, "big") + ser_str(self.deser_fun) + ser_str(self.shmid) + ser_str(self.rdid) + ser_str(self.error)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        l, data = int.from_bytes(data[:8], "big"), data[8:]
        deser_fun_, data = deser_str(data)
        deser_fun = DeserFun(deser_fun_)
        shmid_, data = deser_str(data)
        shmid = ShmId(shmid_)
        rdid_, data = deser_str(data)
        rdid = ReaderId(rdid_)
        error, _ = deser_str(data)
        return cls(l=l, shmid=shmid, rdid=rdid, error=error, deser_fun=deser_fun)


@dataclass(frozen=True, eq=True, slots=True)
class AllocateRequest:
    key: ShmKey
    l: int
    deser_fun: DeserFun

    def ser(self) -> bytes:
        return self.l.to_bytes(8, "big") + ser_str(self.deser_fun) + ser_str(self.key)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        l, data = int.from_bytes(data[:8], "big"), data[8:]
        deser_fun_, data = deser_str(data)
        deser_fun = DeserFun(deser_fun_)
        key_, _ = deser_str(data)
        key = ShmKey(key_)
        return cls(l=l, key=key, deser_fun=deser_fun)


@dataclass(frozen=True, eq=True, slots=True)
class AllocateResponse:
    shmid: ShmId
    error: str

    def ser(self) -> bytes:
        return ser_str(self.shmid) + ser_str(self.error)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        shmid_, data = deser_str(data)
        shmid = ShmId(shmid_)
        error, _ = deser_str(data)
        return cls(shmid=shmid, error=error)


@dataclass(frozen=True, eq=True, slots=True)
class CloseCallback:
    key: ShmKey
    rdid: ReaderId

    def ser(self) -> bytes:
        return ser_str(self.key) + ser_str(self.rdid)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        key_, data = deser_str(data)
        key = ShmKey(key_)
        rdid_, _ = deser_str(data)
        rdid = ReaderId(rdid_)
        return cls(key=key, rdid=rdid)


@dataclass(frozen=True, eq=True, slots=True)
class EmptyCommand:
    def ser(self) -> bytes:
        return b""

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        return cls()


@dataclass(frozen=True, eq=True, slots=True)
class ShutdownCommand(EmptyCommand):
    pass


@dataclass(frozen=True, eq=True, slots=True)
class StatusInquiry(EmptyCommand):
    pass


@dataclass(frozen=True, eq=True, slots=True)
class FreeSpaceRequest(EmptyCommand):
    pass


@dataclass(frozen=True, eq=True, slots=True)
class OkResponse:
    error: str = ""

    def ser(self) -> bytes:
        return ser_str(self.error)

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        error, _ = deser_str(data)
        return cls(error=error)


@dataclass(frozen=True, eq=True, slots=True)
class FreeSpaceResponse:
    free_space: int

    def ser(self) -> bytes:
        return self.free_space.to_bytes(4, "big")

    @classmethod
    def deser(cls, data: memoryview) -> Self:
        free_space = int.from_bytes(data[:4], "big")
        return cls(free_space=free_space)


b2c: dict[bytes, Type[Comm]] = {
    b"\x01": GetRequest,
    b"\x02": GetResponse,
    b"\x03": AllocateRequest,
    b"\x04": AllocateResponse,
    b"\x05": ShutdownCommand,
    b"\x06": StatusInquiry,
    b"\x07": FreeSpaceRequest,
    b"\x08": FreeSpaceResponse,
    b"\x09": OkResponse,
    b"\x0a": CloseCallback,
    b"\x0b": PurgeRequest,
    b"\x0c": DatasetStatusRequest,
}
c2b: dict[Type[Comm], bytes] = {v: k for k, v in b2c.items()}


def ser(comm: Comm) -> bytes:
    m = c2b[type(comm)] + comm.ser()
    return m


def deser(data: bytes) -> Comm:
    mv_data = memoryview(data)
    return b2c[cast(bytes, mv_data[:1])].deser(mv_data[1:])


client_socket_envvar = "CASCADE_SHM_SOCKET"


def publish_socket_addr(sock: int | str) -> None:
    # NOTE the publish is via os.environ, meaning the server
    # process must not be already running, and if it is launched
    # via forkserver the mp manager must not have been launched either,
    # or itself call the publish at the start as well
    if isinstance(sock, int):
        ssock = f"port:{sock}"
    else:
        ssock = f"file:{sock}"
    os.environ[client_socket_envvar] = ssock


def get_socket_addr() -> tuple[socket.socket, int | str]:
    ssock = os.getenv(client_socket_envvar)
    if not ssock:
        raise ShmInternalError(f"missing sock addr in {client_socket_envvar}")
    kind, addr = ssock.split(":", 1)
    if kind == "port":
        addr = int(addr)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    elif kind == "file":
        # TODO can we support SOCK_DGRAM too? Problem with response address
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    else:
        raise ShmInternalError(f"unsupported socket kind: {kind}")
    return sock, addr


def get_client_socket() -> socket.socket:
    sock, addr = get_socket_addr()
    if isinstance(addr, int):
        sock.connect(("localhost", addr))
    else:
        sock.connect(addr)
    return sock


def get_server_socket() -> socket.socket:
    sock, addr = get_socket_addr()
    if isinstance(addr, int):
        sock.bind(("0.0.0.0", addr))
    else:
        try:
            os.unlink(addr)
            logger.warning(f"unlinking at {addr}")
        except FileNotFoundError:
            pass
        sock.bind(addr)
        sock.listen(32)
    return sock
