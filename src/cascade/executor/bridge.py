# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Handles communication between controller and remote executors"""

import logging
import time
from typing import cast

from cascade.executor.checkpoints import build_persist_command, build_retrieve_command, serialize_params
from cascade.executor.comms import GraceWatcher, Listener, ReliableSender
from cascade.executor.comms import default_message_resend_ms as resend_grace_ms
from cascade.executor.executor import heartbeat_grace_ms as executor_heartbeat_grace_ms
from cascade.executor.msg import (
    Ack,
    BackboneAddress,
    DatasetPersistCommand,
    DatasetPersistFailure,
    DatasetPersistSuccess,
    DatasetPublished,
    DatasetPurge,
    DatasetRetrieveCommand,
    DatasetRetrieveFailure,
    DatasetRetrieveSuccess,
    DatasetTransmitCommand,
    DatasetTransmitFailure,
    DatasetTransmitPayload,
    ExecutorExit,
    ExecutorFailure,
    ExecutorRegistration,
    ExecutorShutdown,
    Message,
    RunnerRestartRequest,
    TaskFailure,
    TaskSequence,
)
from cascade.low.core import CheckpointSpec, DatasetId, Environment, HostId, Worker, WorkerId
from cascade.low.exceptions import CascadeError, CascadeInfrastructureError, CascadeInternalError, des
from cascade.low.execution_context import VirtualCheckpointHost
from cascade.low.func import assert_never

logger = logging.getLogger(__name__)

DATA_HOST_PREFIX = "data."


def data_host(host: HostId) -> HostId:
    """Identifier under which the data lane of the given host is registered in the sender."""
    # TODO register both lanes per host in ygg once migrated
    return HostId(DATA_HOST_PREFIX + host)


# grace for executors to confirm shutdown
shutdown_grace_s = 3 * 60


Event = DatasetPublished | DatasetTransmitPayload | DatasetPersistSuccess | DatasetRetrieveSuccess | RunnerRestartRequest
# TODO consider retries here, esp on the Persist/Retrieve Failures
ToShutdown = TaskFailure | ExecutorFailure | DatasetRetrieveFailure | DatasetTransmitFailure | DatasetPersistFailure | ExecutorExit
Unsupported = TaskSequence | DatasetPurge | DatasetTransmitCommand | DatasetPersistCommand | ExecutorShutdown


class Bridge:
    def __init__(self, controller_url: BackboneAddress, expected_executors: int, checkpoint_spec: CheckpointSpec | None = None) -> None:
        self.checkpoint_spec = checkpoint_spec
        self.mlistener = Listener(controller_url)
        self.heartbeat_checker: dict[HostId, GraceWatcher] = {}
        self.transmit_idx_counter = 0
        self.sender = ReliableSender(self.mlistener.address, resend_grace_ms)
        self.environment = Environment(workers={}, host_url_base={})
        logger.debug("about to start receiving registrations")
        try:
            self._await_registrations(expected_executors)
        except BaseException:
            # NOTE the already registered executors must not be left behind, eg due to sigterm
            self.shutdown()
            raise

    def _await_registrations(self, expected_executors: int) -> None:
        registered = 0
        registration_grace = time.time_ns() + 3 * 60 * 1_000_000_000
        while registered < expected_executors:
            messages = self.mlistener.recv_messages(timeout_ms=10_000)
            logger.debug(f"received {messages=}")
            for message in messages:
                if isinstance(message, ExecutorFailure):
                    raise des(message.detail)
                elif not isinstance(message, ExecutorRegistration):
                    # we make sure that even with bad netw we dont send anything else except succ/fail -> InternalError
                    raise CascadeInternalError(f"expected ExecutorRegistration during init, got {type(message)}")
                if message.host in self.sender.hosts or data_host(message.host) in self.sender.hosts:
                    logger.warning(f"double registration of {message.host}, suggesting network congestion")
                    continue
                self.sender.add_host(message.host, message.maddress)
                self.sender.add_host(data_host(message.host), message.daddress)
                for worker in message.workers:
                    self.environment.workers[worker.worker_id] = Worker(cpu=worker.cpu, gpu=worker.gpu, memory_mb=worker.memory_mb)
                self.environment.host_url_base[message.host] = message.url_base
                registered += 1
                self.heartbeat_checker[message.host] = GraceWatcher(2 * executor_heartbeat_grace_ms)
                self.heartbeat_checker[message.host].step()
            if time.time_ns() > registration_grace:
                # most likely means start failures or bad network -> InfrastructureError
                raise CascadeInfrastructureError("failed to receive registration in due time")

    def _send(self, hostId: HostId, message: Message) -> None:
        self.sender.send(hostId, message)

    def get_environment(self) -> Environment:
        return self.environment

    def recv_events(self) -> list[Event]:
        try:
            events: list[Event] = []
            shutdown_reason: None | Exception | Message = None
            while (not events) and (not shutdown_reason):
                # timeout ms matches
                for message in self.mlistener.recv_messages(timeout_ms=resend_grace_ms):
                    if hasattr(message, "host") and isinstance(message.host, str):
                        host = cast(HostId, message.host)
                        self.heartbeat_checker[host].step()
                    if hasattr(message, "worker") and isinstance(message.worker, WorkerId):
                        worker = message.worker
                        self.heartbeat_checker[worker.host].step()
                    if isinstance(message, Event):
                        events.append(message)
                    elif isinstance(message, Ack):
                        self.sender.ack(message.idx)
                    elif isinstance(message, ExecutorRegistration):
                        pass
                    elif isinstance(message, ToShutdown):
                        logger.critical(f"received failure {message=}, proceeding with a shutdown")
                        if isinstance(message, ExecutorExit | ExecutorFailure) and message.host in self.sender.hosts:
                            self.sender.hosts.pop(message.host)
                            self.sender.hosts.pop(data_host(message.host))
                        shutdown_reason = message
                    elif isinstance(message, Unsupported):
                        logger.critical(f"received unexpected {message=}, proceeding with a shutdown")
                        shutdown_reason = message
                    else:
                        assert_never(message)
                failed_heartbeats = (e for e in self.heartbeat_checker.items() if e[1].is_breach() == 2)
                for host, checker in failed_heartbeats:
                    logger.warning(f"{host=} failed to heartbeat for {checker.elapsed_ms() / 1e3:.3f}s")
                self.sender.maybe_retry()
            if shutdown_reason is None:
                return events
        except Exception as e:
            logger.exception("gotten exception, proceeding with a shutdown")
            shutdown_reason = e
        self.shutdown()

        if isinstance(shutdown_reason, CascadeError):
            raise shutdown_reason
        elif isinstance(shutdown_reason, Message) and hasattr(shutdown_reason, "detail") and isinstance(shutdown_reason.detail, str):
            raise des(shutdown_reason.detail)
        else:
            # unknown at this stage is assumed to be InfrastructureError
            raise CascadeInfrastructureError(
                description=f"bridge shutdown: {shutdown_reason!r}",
                parent=shutdown_reason if isinstance(shutdown_reason, Exception) else None,
            )

    def task_sequence(self, taskSequence: TaskSequence) -> None:
        self._send(taskSequence.worker.host, taskSequence)

    def purge(self, host: HostId, ds: DatasetId) -> None:
        m = DatasetPurge(ds=ds)
        self._send(host, m)

    def transmit(self, ds: DatasetId, source: HostId, target: HostId) -> None:
        if source == VirtualCheckpointHost:
            command = build_retrieve_command(self.checkpoint_spec, ds, target)
            self.sender.send(data_host(target), command)
        else:
            m = DatasetTransmitCommand(
                source=source,
                target=target,
                daddress=self.sender.hosts[data_host(target)][1],
                ds=ds,
                idx=self.transmit_idx_counter,
            )
            self.transmit_idx_counter += 1
            self.sender.send(data_host(source), m)

    def persist(self, ds: DatasetId, source: HostId) -> None:
        command = build_persist_command(self.checkpoint_spec, ds, source)
        self.sender.send(data_host(source), command)

    def fetch(self, ds: DatasetId, source: HostId) -> None:
        m = DatasetTransmitCommand(
            source=source,
            target=HostId("controller"),
            daddress=self.mlistener.address,
            ds=ds,
            idx=self.transmit_idx_counter,
        )
        self.transmit_idx_counter += 1
        self.sender.send(data_host(source), m)

    def shutdown(self, grace_s: float = shutdown_grace_s) -> None:
        """Sends shutdown to all registered executors, awaits their confirmation for up to `grace_s`.
        Idempotent -- once executors confirmed, or grace elapsed, subsequent calls are no-op"""
        m = ExecutorShutdown()
        for host in self.sender.hosts.keys():
            if not host.startswith(DATA_HOST_PREFIX):
                self._send(host, m)
        shutdown_grace = time.time_ns() + int(grace_s * 1_000_000_000)
        while self.sender.hosts and time.time_ns() < shutdown_grace:
            # we want to consume all those exit messages
            for message in self.mlistener.recv_messages():
                if isinstance(message, ExecutorExit | ExecutorFailure):
                    if message.host in self.sender.hosts:
                        self.sender.hosts.pop(message.host)
                        self.sender.hosts.pop(data_host(message.host))
                else:
                    logger.warning(f"ignoring {type(message)}")
        if self.sender.hosts:
            logger.warning(f"not all hosts exited during grace period: {self.sender.hosts.keys()}, quitting anyway")
            self.sender.hosts.clear()
