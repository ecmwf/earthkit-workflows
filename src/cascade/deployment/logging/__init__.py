# (C) Copyright 2026- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Logging setup and configuration for any process and deployment

Assumed to propagate in a cascading manner:
 - infrastructure operator configures gateway with logging as cli param,
 - gateway spawns a launcher for each individual job
   - logging config propagated via cli param / other means for troika,slurm,k8s,
 - each launcher spawns procesess for controller and executors
   - logging config propagated via proc kwarg
 - each executor additionally spawns shm server, data server, individual runners
   - only logging dict propagated, via proc kwarg

This cascading manner accumulates keyed context (`LoggingConfig.context`) as it goes -- the gateway
adds its start time (createdAt), and for each launched job the jobId and the job enqueue time (createdAt);
the local/dist launcher adds the host. The context is resolved against path templates only when a process
sets up its logging: `gateway_path_template` for the gateway's own log, `job_path_template` for every process
of every job. This distinguishes individual log streams and lets the deployer choose the file layout.

We currently use LoggingConfig pydantic model for all logging configs, and pass
that through cli params via base64 of the json -- not human-practical, but safe

We don't expose much config options -- but any addition to the LoggingConfig class
gets propagated to all places that initiate logging. That is, any logging change
can be implemented fully within this module
"""

import datetime as dt
import enum
import logging
import logging.config
import pathlib
import string
from dataclasses import dataclass
from typing import Any, Literal, Mapping, cast

import pybase64
from pydantic import Field, field_validator
from typing_extensions import Self

import cascade.deployment.logging.defaults as defaults
from cascade.low.func import CascadeBaseModel
from cascade.low.serde import json_loads


class LoggingKey(enum.StrEnum):
    """Keys of the logging context and of the path templates"""

    jobId = "jobId"
    createdAt = "createdAt"
    host = "host"
    role = "role"


# NOTE keys of the gateway template, all of them are taken from the context
GATEWAY_KEYS = frozenset({LoggingKey.createdAt})
# NOTE keys of the job template that are taken from the context. The role is not propagated, it is known to each process
JOB_CONTEXT_KEYS = frozenset({LoggingKey.jobId, LoggingKey.createdAt, LoggingKey.host})
JOB_KEYS = JOB_CONTEXT_KEYS | {LoggingKey.role}
# NOTE a job template must distinguish processes, thus needs both of these
JOB_REQUIRED_KEYS = frozenset({LoggingKey.host, LoggingKey.role})
CONTEXT_KEYS = GATEWAY_KEYS | JOB_CONTEXT_KEYS


class LoggingContextMissing(ValueError):
    """A logging path template references a key that is not set in the logging context"""


def created_at_token(value: dt.datetime) -> str:
    """UTC timestamp in the form YYYYmmddTHHMMSSZ. Naive datetimes are assumed to be UTC"""
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _template_keys(template: str, name: str) -> set[str]:
    keys: set[str] = set()
    for _, field_name, format_spec, conversion in string.Formatter().parse(template):
        if field_name is None:
            continue
        if not field_name.isidentifier():
            raise ValueError(f"{name}: only plain named fields are allowed, got {field_name!r}")
        if format_spec or conversion:
            raise ValueError(f"{name}: format specs and conversions are not allowed, got {field_name!r}")
        keys.add(field_name)
    return keys


class LoggingConfig(CascadeBaseModel):
    formatter: Literal["line", "json"] = "line"
    """Line is standard python logging, json uses structured logging"""
    gateway_path_template: str | None = None
    """Path prefix template of the gateway's own log files, with the key createdAt (gateway start); .logs.txt is appended.
    If None the gateway logs to stdout. Parent directories are created as needed."""
    job_path_template: str | None = None
    """Path prefix template for every process of every job, with the keys jobId, createdAt, host and role (the latter two required).
    The controller runs with host "controller"; executors and their subprocesses with host_<i>.
    If None job processes log to stdout. Parent directories are created as needed."""
    context: dict[LoggingKey, str] = Field(default_factory=dict)
    """Values accumulated while the config propagates (jobId, createdAt, host). Not intended to be set by the deployer."""
    disable: bool = False
    ignore: bool = False

    @field_validator("gateway_path_template")
    @classmethod
    def _validate_gateway_template(cls, value: str | None) -> str | None:
        if value is not None:
            unknown = _template_keys(value, "gateway_path_template") - GATEWAY_KEYS
            if unknown:
                raise ValueError(f"gateway_path_template: unknown keys {sorted(unknown)}, allowed {sorted(GATEWAY_KEYS)}")
        return value

    @field_validator("job_path_template")
    @classmethod
    def _validate_job_template(cls, value: str | None) -> str | None:
        if value is not None:
            keys = _template_keys(value, "job_path_template")
            unknown = keys - JOB_KEYS
            if unknown:
                raise ValueError(f"job_path_template: unknown keys {sorted(unknown)}, allowed {sorted(JOB_KEYS)}")
            missing = JOB_REQUIRED_KEYS - keys
            if missing:
                raise ValueError(f"job_path_template: must contain {sorted(missing)}")
        return value

    def ser_cliparam(self) -> str:
        return pybase64.b64encode(self.model_dump_json().encode("utf-8")).decode("utf-8")

    def withContext(self, values: Mapping[LoggingKey, str]) -> Self:
        keys = {LoggingKey(k) for k in values}
        unknown = keys - CONTEXT_KEYS
        if unknown:
            raise ValueError(f"unsupported logging context keys {sorted(unknown)}, allowed {sorted(CONTEXT_KEYS)}")
        return self.model_copy(update={"context": {**self.context, **{LoggingKey(k): v for k, v in values.items()}}})


DefaultLoggingConfig = LoggingConfig()


@dataclass(frozen=True, eq=True, slots=True)
class ProcessLogPaths:
    logs: str
    stdout: str
    stderr: str


def _paths_for(prefix: pathlib.Path) -> ProcessLogPaths:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    return ProcessLogPaths(
        logs=f"{prefix}.logs.txt",
        stdout=f"{prefix}.stdout.txt",
        stderr=f"{prefix}.stderr.txt",
    )


def _resolve(
    template: str, context: Mapping[LoggingKey, str], keys: frozenset[LoggingKey], extra: Mapping[LoggingKey, str], what: str
) -> pathlib.Path:
    values = {k.value: v for k, v in context.items() if k in keys}
    values.update({k.value: v for k, v in extra.items()})
    try:
        return pathlib.Path(template.format_map(values))
    except KeyError as e:
        raise LoggingContextMissing(f"{what} logging template requires {e.args[0]} which is not set") from e


def gateway_log_paths(loggingConfig: LoggingConfig) -> ProcessLogPaths | None:
    if loggingConfig.gateway_path_template is None:
        return None
    prefix = _resolve(loggingConfig.gateway_path_template, loggingConfig.context, GATEWAY_KEYS, {}, "gateway")
    return _paths_for(prefix)


def process_log_paths(loggingConfig: LoggingConfig, role: str) -> ProcessLogPaths | None:
    if loggingConfig.job_path_template is None:
        return None
    prefix = _resolve(loggingConfig.job_path_template, loggingConfig.context, JOB_CONTEXT_KEYS, {LoggingKey.role: role}, f"role {role}")
    return _paths_for(prefix)


def as_dict_config(loggingConfig: LoggingConfig, paths: ProcessLogPaths | None) -> dict[str, Any]:
    if loggingConfig.disable:
        return {"version": 1, "disable_existing_loggers": True}
    if paths is not None:
        handler = defaults.handlers["filename"](paths.logs)  # ty:ignore[not-callable] # sloppy typing on my side
    else:
        handler = defaults.handlers["stdout"]
    return {
        **defaults.base,
        **cast(dict, handler),
        **defaults.formatters[loggingConfig.formatter],
    }


def init_from_obj(loggingConfig: LoggingConfig, paths: ProcessLogPaths | None) -> None:
    if loggingConfig.ignore:
        return
    logging.config.dictConfig(as_dict_config(loggingConfig, paths))


def parse_cliparam(cliparam: str | None, role: str) -> LoggingConfig:
    if cliparam is not None:
        return LoggingConfig(**json_loads(pybase64.b64decode(cliparam.encode("utf-8"))))
    logging.getLogger(__name__).warning(f"using default config for logging at {role}")
    return DefaultLoggingConfig


def init_gateway_from_cliparam(cliparam: str | None, now: dt.datetime | None = None) -> LoggingConfig:
    """Parses the config, sets the createdAt context to the gateway start (`now`, default current UTC time),
    initialises logging of the gateway itself via gateway_path_template, and returns the config with the context"""
    loggingConfig = parse_cliparam(cliparam, "gateway")
    loggingConfig = loggingConfig.withContext({LoggingKey.createdAt: created_at_token(now or dt.datetime.now(dt.timezone.utc))})
    init_from_obj(loggingConfig, gateway_log_paths(loggingConfig))
    return loggingConfig


def init_from_cliparam(cliparam: str | None, role: str, host: str | None = None) -> LoggingConfig:
    """Parses the config, adds the host to the context if given, initialises logging for the role"""
    loggingConfig = parse_cliparam(cliparam, role)
    if host is not None:
        loggingConfig = loggingConfig.withContext({LoggingKey.host: host})
    init_from_obj(loggingConfig, process_log_paths(loggingConfig, role))
    return loggingConfig
