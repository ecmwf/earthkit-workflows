# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
import threading
from typing import Any

import zmq

from cascade.ygg.func import YggInternalError
from cascade.ygg.types import Address, Lane

logger = logging.getLogger(__name__)

_local = threading.local()


def get_context() -> zmq.Context:
    if not hasattr(_local, "context"):
        _local.context = zmq.Context()
    return _local.context


def ensure_clean_zmq_state() -> None:
    """When a process has potentially started via a fork, there may be
    a remnant of parent's zmq context, therefore it is imperative to
    destoy it. Additionally, in tests the context may be left in
    an unpractical state, requiring a delete at the start"""
    # NOTE this is not intended as a general purpose teardown method, rather,
    # its a startup method. Teardown via atexit register would be at odds
    # with the storage being thread local
    # Close cached callback sockets before destroying the context they belong to
    if hasattr(_local, "callback_sockets"):
        for sock in _local.callback_sockets.values():
            sock.close(linger=0)
        del _local.callback_sockets
    if hasattr(_local, "context"):
        _local.context.destroy(linger=0)
        del _local.context


def get_callback_socket(address: str, linger_ms: int) -> zmq.Socket:
    """Return a cached thread-local PUSH socket for the given address.

    Using a persistent socket per destination avoids the open/LINGER/close cycle
    that would accumulate OS file descriptors when sending many short messages.
    ZMQ's IO thread holds the underlying transport fd alive for ``linger_ms`` after
    each close(), so creating a new socket per callback() call leads to hundreds of
    lingering fds at any given time.
    """
    # NOTE this has a slight downside that we never close the sockets until
    # the program finishes. We expect the number of sockets to be bound,
    # as the hosts are static. If this ever ceases to be true, introduce some
    # ttl and eviction here
    # NOTE ideally, this whole method gets refactored into OutboundTransport,
    # to have a unified persistent socket management
    if not hasattr(_local, "callback_sockets"):
        _local.callback_sockets = {}
    sock: zmq.Socket | None = _local.callback_sockets.get(address)
    if sock is None or sock.closed:
        sock = get_context().socket(zmq.PUSH)
        sock.set(zmq.LINGER, linger_ms)
        sock.connect(address)
        _local.callback_sockets[address] = sock
    return sock


class OutboundTransport:
    def __init__(self, linger_ms: int) -> None:
        self._linger_ms = linger_ms
        self._sockets: dict[Address, zmq.Socket] = {}

    def _socket_for(self, address: Address) -> zmq.Socket:
        socket = self._sockets.get(address)
        if socket is not None:
            return socket
        socket = get_context().socket(zmq.PUSH)
        socket.set(zmq.LINGER, self._linger_ms)
        socket.connect(address)
        self._sockets[address] = socket
        return socket

    def describe_state(self) -> dict[str, Any]:
        return {address: _describe_socket(socket) for address, socket in self._sockets.items()}

    def send_multipart(self, address: Address, frames: tuple[bytes, ...], copy: bool = True) -> None:
        self._socket_for(address).send_multipart(frames, copy=copy)

    def send_single(self, address: Address, frame: bytes) -> None:
        self._socket_for(address).send(frame)

    def close(self) -> None:
        for socket in self._sockets.values():
            socket.close()
        self._sockets.clear()


class MultiLaneListener:
    def __init__(self, bind_addresses: dict[Lane, str], linger_ms: int) -> None:
        self._poller = zmq.Poller()
        self._socket_by_lane: dict[Lane, zmq.Socket] = {}
        self._lane_by_socket_id: dict[int, Lane] = {}
        self._addresses: dict[Lane, Address] = {}

        for lane, bind_address in bind_addresses.items():
            socket = get_context().socket(zmq.PULL)
            socket.set(zmq.LINGER, linger_ms)
            address = self._bind(socket, bind_address)
            self._socket_by_lane[lane] = socket
            self._lane_by_socket_id[id(socket)] = lane
            self._addresses[lane] = address
            self._poller.register(socket, flags=zmq.POLLIN)

    def describe_state(self) -> dict[str, Any]:
        return {lane: _describe_socket(socket) for lane, socket in self._socket_by_lane.items()}

    def _bind(self, socket: zmq.Socket, bind_address: str) -> Address:
        if bind_address.endswith(":*"):
            base = bind_address[: -len(":*")]
            port = socket.bind_to_random_port(base)
            return Address(f"{base}:{port}")
        socket.bind(bind_address)
        return Address(bind_address)

    def address_for(self, lane: Lane) -> Address:
        address = self._addresses.get(lane)
        if address is None:
            raise YggInternalError(f"ygg listener does not expose lane {lane}")
        return address

    def poll(self, timeout_ms: int | None) -> list[tuple[Lane, list[bytes]]]:
        ready = self._poller.poll(timeout_ms if timeout_ms is not None else None)
        messages: list[tuple[Lane, list[bytes]]] = []
        while ready:
            for socket, _ in ready:
                lane = self._lane_by_socket_id[id(socket)]
                messages.append((lane, socket.recv_multipart()))
            # NOTE this looping is *critical* -- otherwise at most one message
            # per socket would be consumed!
            ready = self._poller.poll(0)
        return messages

    def close(self) -> None:
        for socket in self._socket_by_lane.values():
            socket.close()
        self._socket_by_lane.clear()
        self._lane_by_socket_id.clear()
        self._addresses.clear()


def _describe_socket(socket: zmq.Socket) -> dict[str, Any]:
    return {
        "type": socket.getsockopt(zmq.TYPE),
        "events": socket.getsockopt(zmq.EVENTS),
        "endpoint": socket.getsockopt_string(zmq.LAST_ENDPOINT),
        "fd": socket.getsockopt(zmq.FD),
    }
