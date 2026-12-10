# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""This module defines all messages used to communicate in between executor instances, as well
as externally to eg Controller or Runner
"""

# TODO split into message categories: worker-only, data-only, regular -- or smth like that

# NOTE about representation -- we could have gone with pydantic, but since we wouldnt use
# its native serde to json (due to having binary data, sets, etc), validation or swagger
# generation, there is no point in the overhead. We are sticking to plain dataclasses

# NOTE we dont apply any serde version into the messages, we assume *all* processes
# participating in cascade computation come from the exact same install (commit hash)

from dataclasses import dataclass
from typing import NewType, TypeVar, dataclass_transform

from cascade.low.core import CheckpointStorageType, DatasetId, HostId, TaskId, WorkerId
from cascade.shm.api import DeserFun

# Meta

_T = TypeVar("_T")  # NOTE remove once 3.11 gone


@dataclass_transform(frozen_default=True, eq_default=True)
def message(cls: type[_T]) -> type[_T]:
    return dataclass(frozen=True, eq=True, slots=True)(cls)


BackboneAddress = NewType("BackboneAddress", str)  # eg zmq address

## Msgs


@message
class Syn:
    idx: int
    addr: BackboneAddress


@message
class Ack:
    idx: int


@message
class TaskSequence:
    worker: WorkerId  # worker for running those tasks
    tasks: tuple[TaskId, ...]  # to be executed in the given order
    publish: frozenset[DatasetId]  # set of outputs to be published
    extra_env: tuple[tuple[str, str], ...]  # extra env var to set
    requires_new_worker: bool = False  # whether the first task needs a freshly started worker


@message
class TaskFailure:
    worker: WorkerId
    task: TaskId | None
    detail: str


@message
class RunnerRestartRequest:
    # Sent by runner when it realizes it cant continue but a restart may help
    # For example when encountering pip install conflict with accumulated state
    worker: WorkerId
    remainder: TaskSequence


@message
class DatasetPublished:
    origin: WorkerId | HostId
    ds: DatasetId
    transmit_idx: int | None


@message
class DatasetPurge:
    ds: DatasetId


@message
class DatasetTransmitCommand:
    source: HostId
    target: HostId
    daddress: BackboneAddress
    ds: DatasetId
    idx: int  # TODO consider using in tracing all over. Would need scheduler to assign it


@message
class DatasetPersistCommand:
    source: HostId
    ds: DatasetId
    storage_type: CheckpointStorageType
    persist_params: str  # storage-type-specific serialization of params


@message
class DatasetTransmitPayloadHeader:
    confirm_address: BackboneAddress
    confirm_idx: int
    ds: DatasetId
    deser_fun: DeserFun


@message
class DatasetTransmitPayload:
    # NOTE separated into two submessages so that sending over wire can be done as two frames
    header: DatasetTransmitPayloadHeader
    value: bytes


@message
class DatasetTransmitFailure:
    host: HostId
    detail: str


@message
class DatasetPersistFailure:
    host: HostId
    detail: str


@message
class DatasetPersistSuccess:
    host: HostId
    ds: DatasetId


@message
class DatasetRetrieveCommand:
    target: HostId
    ds: DatasetId
    storage_type: CheckpointStorageType
    retrieve_params: str  # storage-type-specific serialization of params


@message
class DatasetRetrieveFailure:
    host: HostId
    detail: str


@message
class DatasetRetrieveSuccess:
    host: HostId
    ds: DatasetId


@message
class ExecutorFailure:
    host: HostId
    detail: str


@message
class ExecutorExit:
    host: HostId


@message
class Worker:
    # NOTE keep in sync with low.core.Worker
    worker_id: WorkerId
    cpu: int
    gpu: int
    memory_mb: int


@message
class ExecutorRegistration:
    host: HostId
    maddress: BackboneAddress
    daddress: BackboneAddress
    url_base: str  # used for eg dist comms init
    workers: tuple[Worker, ...]


@message
class ExecutorShutdown:
    pass


@message
class WorkerReady:
    worker: WorkerId


@message
class WorkerShutdown:
    pass


# NOTE it would be nice to have this automatically derived -- but how?
# Doing it for runtime is easy, but this is a pure static information for `ty`
Message = (
    Syn
    | Ack
    | TaskSequence
    | TaskFailure
    | DatasetPublished
    | DatasetPurge
    | DatasetTransmitCommand
    | DatasetTransmitPayload
    | DatasetTransmitFailure
    | DatasetPersistCommand
    | DatasetPersistFailure
    | DatasetPersistSuccess
    | DatasetRetrieveCommand
    | DatasetRetrieveFailure
    | DatasetRetrieveSuccess
    | ExecutorFailure
    | ExecutorExit
    | ExecutorRegistration
    | ExecutorShutdown
    | WorkerReady
    | WorkerShutdown
    | RunnerRestartRequest
)
