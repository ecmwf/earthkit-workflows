# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The recv-loop of `gateway`, as well as basic deser. Actual business logic happens in `gateway.router`,
here we just match the right method of `gateway.router` based on what message we parsed
"""

import logging
import os
import socket

import pybase64
import zmq

import cascade.executor.platform as platform
import cascade.gateway.api as api
from cascade.deployment.logging import init_gateway_from_cliparam
from cascade.gateway.client import parse_request, serialize_response
from cascade.gateway.router import JobRouter
from cascade.gateway.spawning import prepare_install_spec
from cascade.low.exceptions import CascadeInternalError
from cascade.low.serde import json_loads
from cascade.ygg.api import YggNode
from cascade.ygg.types import Address

logger = logging.getLogger(__name__)


def _error_response(rr: bytes, error: str) -> api.CascadeGatewayAPI:
    """Response for a request that could not be handled. Matches the request class when it is recognisable"""
    try:
        clazz = json_loads(rr).get("clazz")
    except Exception:
        clazz = None
    if clazz == "SubmitJobRequest":
        return api.SubmitJobResponse(job_id=None, error=error)
    if clazz == "JobProgressRequest":
        return api.JobProgressResponse(progresses={}, datasets={}, error=error, queue_length=-1)
    if clazz == "ResultRetrievalRequest":
        return api.ResultRetrievalResponse(result=None, error=error)
    if clazz == "ResultDeletionRequest":
        return api.ResultDeletionResponse(error=error)
    if clazz == "ShutdownRequest":
        return api.ShutdownResponse(error=error)
    return api.UnknownResponse(error=error)


def handle_fe(sock: zmq.Socket, jobs: JobRouter) -> bool:
    rr = sock.recv()
    try:
        # NOTE collects stragglers whose completion was reported before their process exited
        jobs.reap_and_maybe_evict()
    except Exception:
        logger.exception("failed to reap and evict")
    try:
        m = parse_request(rr)
    except Exception as e:
        sock.send(serialize_response(_error_response(rr, repr(e))))
        return False
    logger.debug(f"received frontend request {m}")
    rv: api.CascadeGatewayAPI
    if isinstance(m, api.SubmitJobRequest):
        try:
            job_id, error = jobs.enqueue_job(m.job)
            rv = api.SubmitJobResponse(job_id=job_id, error=error)
        except Exception as e:
            logger.exception(f"failed to spawn a job: {m}")
            rv = api.SubmitJobResponse(job_id=None, error=repr(e))
    elif isinstance(m, api.JobProgressRequest):
        try:
            rv = jobs.progress_of(m.job_ids, m.detailed_report)
        except Exception as e:
            logger.exception(f"failed to get progress of: {m}")
            rv = api.JobProgressResponse(progresses={}, datasets={}, error=repr(e), queue_length=-1)
    elif isinstance(m, api.ResultRetrievalRequest):
        try:
            result, error = jobs.get_result(m.job_id, m.dataset_id)
            if error is not None:
                rv = api.ResultRetrievalResponse(result=None, error=error)
            elif result is None:
                rv = api.ResultRetrievalResponse(result=None, error="unexpected empty result")
            else:
                encoded = pybase64.b64encode(result).decode("ascii")
                rv = api.ResultRetrievalResponse(result=encoded, error=None)
        except Exception as e:
            logger.exception(f"failed to get result: {m}")
            rv = api.ResultRetrievalResponse(result=None, error=repr(e))
    elif isinstance(m, api.ResultDeletionRequest):
        try:
            error = "\n".join(jobs.delete_results(m.datasets))
            rv = api.ResultDeletionResponse(error=error if error else None)
        except Exception as e:
            logger.exception(f"failed to get result: {m}")
            rv = api.ResultDeletionResponse(error=repr(e))
    elif isinstance(m, api.ShutdownRequest):
        try:
            errors = jobs.shutdown(m.only_these)
            rv = api.ShutdownResponse(error="\n".join(errors) if errors else None)
        except Exception as e:
            logger.exception(f"failed to shutdown: {m}")
            rv = api.ShutdownResponse(error=repr(e))
    else:
        logger.error(f"unexpected message type in gateway handle_fe: {type(m)}")
        rv = _error_response(rr, f"unexpected message type: {type(m)}")
    response = serialize_response(rv)
    sock.send(response)
    return isinstance(m, api.ShutdownRequest) and m.only_these is None


def serve(
    url: str,
    loggingConfigSer: str | None = None,
    troika_config: str | None = None,
    shared_path: str | None = None,
    max_concurrent_jobs: int | None = None,
    max_jobs_history: int = 20,
    max_queue_length: int = 50,
    report_transport: str = "tcp",
) -> None:
    loggingConfig = init_gateway_from_cliparam(loggingConfigSer)
    # NOTE so that on sigterm we get to the `finally` below and terminate all jobs
    platform.install_sigterm_exit()
    logger.info(f"gateway starting to serve on host {socket.getfqdn()}")
    install_spec = prepare_install_spec(shared_path)
    if report_transport == "tcp":
        # Bind to all interfaces so that the gateway is reachable on all network
        # interfaces (important when the gateway has multiple NICs and controllers
        # connect via a different interface than the one hostname resolves to locally).
        # The reported address uses the actual hostname so remote controllers can
        # resolve and connect to it.
        ext_hostname = platform.get_bindabble_self()
        ygg = YggNode("tcp://0.0.0.0:*")
        actual_port = ygg.control_address.split(":")[-1]
        ygg.control_address = Address(f"tcp://{ext_hostname}:{actual_port}")
    elif report_transport == "ipc":
        bind = f"ipc:///tmp/gateway.{os.getpid()}.socket"
        ygg = YggNode(bind)
    else:
        raise NotImplementedError(report_transport)
    poller = zmq.Poller()

    fe = zmq.Context().socket(zmq.REP)
    fe.bind(url)
    # TODO migrate fe socket to ygg once REP socket type supported
    ygg_control_socket = ygg._listener._socket_by_lane["control"]
    poller.register(fe, flags=zmq.POLLIN)
    poller.register(ygg_control_socket, flags=zmq.POLLIN)
    jobs = JobRouter(
        ygg,
        loggingConfig,
        troika_config,
        shared_path,
        install_spec,
        max_concurrent_jobs,
        max_jobs_history,
        max_queue_length,
    )

    logger.debug("entering recv loop")
    is_break = False
    try:
        while not is_break:
            ready = poller.poll(None)
            for sock, _ in ready:
                if sock == fe:
                    is_break = handle_fe(sock, jobs)
                elif sock == ygg_control_socket:
                    try:
                        jobs.handle_reports()
                    except Exception:
                        logger.exception("failed to handle controller reports")
                else:
                    raise CascadeInternalError(f"unexpected socket in gateway poller loop: {sock=}")
    finally:
        # NOTE covers regular shutdown (where its a no-op), exceptions, sigterm and keyboard interrupt
        try:
            jobs.shutdown(None)
        except Exception:
            logger.exception("failed to shutdown jobs")
        fe.close()
        ygg.close()
