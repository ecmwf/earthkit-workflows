# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Here we spin a fullblown executor instance, submit a job to it, and observe that the right zmq messages
get sent out. In essence, we build a pseudo-controller in this test.
"""

import logging
import time
from logging.config import dictConfig

import numpy as np
import pytest

import cascade.executor.platform as platform
import cascade.executor.serde as serde
from cascade.deployment.logging import DefaultLoggingConfig
from cascade.executor.comms import Listener, callback, send_data
from cascade.executor.config import logging_config
from cascade.executor.executor import Executor
from cascade.executor.msg import (
    Ack,
    BackboneAddress,
    DatasetPublished,
    DatasetPurge,
    DatasetTransmitCommand,
    DatasetTransmitPayload,
    DatasetTransmitPayloadHeader,
    ExecutorExit,
    ExecutorRegistration,
    ExecutorShutdown,
    Syn,
    TaskSequence,
    Worker,
)
from cascade.executor.platform import get_mp_ctx
from cascade.low.core import (
    DatasetId,
    HostId,
    JobInstance,
    JobInstanceRich,
    Task2TaskEdge,
    TaskDefinition,
    TaskId,
    TaskInstance,
    WorkerId,
)
from cascade.ygg.transport import ensure_clean_zmq_state

logger = logging.getLogger(__name__)


def launch_executor(job_instance: JobInstance, controller_address: BackboneAddress, portBase: int, test_name: str):
    dictConfig(logging_config)
    ensure_clean_zmq_state()
    executor = Executor(
        JobInstanceRich(jobInstance=job_instance, checkpointSpec=None),
        controller_address,
        4,
        HostId(f"{test_name}executor"),
        portBase,
        None,
        DefaultLoggingConfig,
        "tcp://localhost",
    )
    executor.register()
    executor.recv_loop()


@pytest.mark.concurrency_filelock("conflictInExecutorHostname")
def test_executor():
    # job
    def test_func(x: np.ndarray) -> np.ndarray:
        return x + 1

    task_definition = TaskDefinition(
        func=TaskDefinition.func_enc(test_func),
        environment=[],
        input_schema={"x": "ndarray"},
        output_schema=[("o", "ndarray")],
    )
    source = TaskInstance(
        definition=task_definition,
        static_input_kw={"x": np.array([1.0])},
        static_input_ps={},
    )
    source_o = DatasetId(TaskId("source"), "o")
    sink = TaskInstance(
        definition=task_definition,
        static_input_kw={},
        static_input_ps={},
    )
    sink_o = DatasetId(TaskId("sink"), "o")
    job = JobInstance(
        tasks={TaskId("source"): source, TaskId("sink"): sink},
        edges=[Task2TaskEdge(source=source_o, sink_task=TaskId("sink"), sink_input_kw="x", sink_input_ps=None)],
    )

    # cluster setup
    c1 = BackboneAddress("tcp://localhost:12545")
    m1 = BackboneAddress(f"tcp://{platform.get_bindabble_self()}:12546")
    d1 = BackboneAddress(f"tcp://{platform.get_bindabble_self()}:12547")
    p = get_mp_ctx("executor-loc").Process(target=launch_executor, args=(job, c1, 12546, "executor1"))
    import time

    time.sleep(1)
    # NOTE important -- we need to launch the listener *after* the process, to not fork the zmq context
    l = Listener(c1)  # controller

    # run
    p.start()
    try:
        # register
        ms = l.recv_messages(None)
        expected_registration = ExecutorRegistration(
            host=HostId("executor1executor"),
            maddress=m1,
            daddress=d1,
            workers=tuple(
                Worker(
                    worker_id=WorkerId(HostId("executor1executor"), f"w{i}"),
                    cpu=1,
                    gpu=0,
                    memory_mb=1024,
                )
                for i in range(4)
            ),
            url_base="tcp://localhost",
        )
        assert len(ms) >= 1
        for m in ms:
            # we may receive the registration multiple times due to retries
            assert m == expected_registration

        # submit graph
        w0 = WorkerId(HostId("executor1executor"), "w0")
        callback(
            m1,
            TaskSequence(
                worker=w0,
                tasks=(
                    TaskId("source"),
                    TaskId("sink"),
                ),
                publish=frozenset({sink_o}),
                extra_env=(),
            ),
        )
        # NOTE we need to expect source_o dataset too, because of no finegraining for host-wide and worker-only
        expected = {
            DatasetPublished(origin=w0, ds=source_o, transmit_idx=None),
            DatasetPublished(origin=w0, ds=sink_o, transmit_idx=None),
        }
        while expected:
            ms = l.recv_messages()
            for m in ms:
                if not isinstance(m, ExecutorRegistration):  # there may be extra due to retries
                    assert isinstance(m, DatasetPublished)
                    expected.remove(m)

        # retrieve result
        callback(
            d1,
            DatasetTransmitCommand(
                ds=sink_o,
                idx=0,
                source=HostId("executor1executor"),
                target=HostId("controller"),
                daddress=c1,
            ),
        )
        ms = l.recv_messages()
        assert len(ms) == 1 and isinstance(ms[0], DatasetTransmitPayload) and ms[0].header.ds == DatasetId(task=TaskId("sink"), output="o")
        assert serde.des_output(ms[0].value, "int", ms[0].header.deser_fun)[0] == 3.0

        # purge, store, run partial and fetch again
        callback(m1, DatasetPurge(ds=sink_o))
        value, deser_fun = serde.ser_output(np.array([10.0]), "ndarray")
        payload = DatasetTransmitPayload(
            header=DatasetTransmitPayloadHeader(ds=source_o, confirm_idx=1, confirm_address=c1, deser_fun=deser_fun),
            value=value,
        )
        syn = Syn(1, c1)
        send_data(d1, payload, syn)
        expected = {
            Ack(idx=1),
            DatasetPublished(origin=HostId("executor1executor"), ds=source_o, transmit_idx=1),
        }
        while expected:
            ms = l.recv_messages()
            for m in ms:
                if not isinstance(m, ExecutorRegistration):  # there may be extra due to retries
                    logger.debug(f"about to remove received message {m}")
                    assert isinstance(m, (Ack, DatasetPublished))
                    expected.remove(m)
        callback(m1, TaskSequence(worker=w0, tasks=(TaskId("sink"),), publish=frozenset({sink_o}), extra_env=()))
        expected = [
            DatasetPublished(w0, ds=sink_o, transmit_idx=None),
        ]
        while expected:
            ms = l.recv_messages()
            for m in ms:
                assert m == expected[0]
                expected.pop(0)
        callback(
            d1,
            DatasetTransmitCommand(
                ds=sink_o,
                idx=2,
                source=HostId("executor1executor"),
                target=HostId("controller"),
                daddress=c1,
            ),
        )
        # NOTE the below ceased to work since we introduced retries. Now recomputation of a result after a purge is not possible
        # assert len(ms) == 1 and isinstance(ms[0], DatasetTransmitPayload) and ms[0].header.ds == DatasetId(task='sink', output='o')
        # assert serde.des_output(ms[0].value, 'ndarray', ms[0].header.deser_fun)[0] == 11.
        # callback(ms[0].header.confirm_address, DatasetTransmitConfirm(idx=ms[0].header.confirm_idx))

        # shutdown
        callback(m1, ExecutorShutdown())
        # NOTE the executor sends Exit only after its cleanup finished, which takes a while
        exit_received = False
        deadline = time.monotonic() + 30
        while not exit_received and time.monotonic() < deadline:
            exit_received = ExecutorExit(host=HostId("executor1executor")) in l.recv_messages()
        assert exit_received
        p.join()
    except:
        if p.is_alive():
            callback(m1, ExecutorShutdown())
            import time

            time.sleep(1)
            p.kill()
        raise
