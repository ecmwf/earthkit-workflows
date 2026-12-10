# (C) Copyright 2026- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime as dt
from pathlib import Path

import pytest
from pydantic import ValidationError

from cascade.deployment.logging import (
    LoggingConfig,
    LoggingContextMissing,
    LoggingKey,
    as_dict_config,
    created_at_token,
    gateway_log_paths,
    process_log_paths,
)


def test_as_dict_config_uses_logs_suffix(tmp_path: Path) -> None:
    cfg = LoggingConfig(job_path_template=str(tmp_path / "{host}.{role}")).withContext({LoggingKey.host: "host_0"})
    dict_config = as_dict_config(cfg, process_log_paths(cfg, "worker_w0"))
    handler = dict_config["handlers"]["default"]
    assert handler["class"] == "logging.FileHandler"
    assert handler["filename"] == str(tmp_path / "host_0.worker_w0.logs.txt")


def test_as_dict_config_stdout() -> None:
    dict_config = as_dict_config(LoggingConfig(), None)
    assert dict_config["handlers"]["default"]["class"] != "logging.FileHandler"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gateway_path_template": "/x/{jobId}"},
        {"job_path_template": "/x/{foo}/{host}.{role}"},
        {"gateway_path_template": "/x/{}"},
        {"job_path_template": "/x/{0}/{host}.{role}"},
        {"job_path_template": "/x/{host:>5}.{role}"},
        {"job_path_template": "/x/{host!r}.{role}"},
        {"job_path_template": "/x/{jobId}"},
        {"job_path_template": "/x/{role}"},
        {"job_path_template": "/x/{host}"},
    ],
)
def test_template_validation_rejects(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        LoggingConfig(**kwargs)


def test_template_validation_accepts() -> None:
    LoggingConfig(gateway_path_template="/x/gateway", job_path_template="/x/{jobId}/{createdAt}.{host}.{role}")
    LoggingConfig(gateway_path_template="/x/{createdAt}", job_path_template="{host}.{role}")


def test_path_base_rejected() -> None:
    with pytest.raises(ValidationError):
        LoggingConfig(path_base="/tmp/x.")  # ty: ignore[unknown-argument]


def test_process_log_paths_examples(tmp_path: Path) -> None:
    cfg = LoggingConfig(job_path_template=str(tmp_path / "job-{createdAt}-{jobId}" / "{host}.{role}"))
    cfg = cfg.withContext({LoggingKey.jobId: "abc", LoggingKey.createdAt: "20260515T101113Z", LoggingKey.host: "host_0"})
    paths = process_log_paths(cfg.withContext({LoggingKey.host: "controller"}), "controller")
    assert paths is not None
    assert paths.logs == str(tmp_path / "job-20260515T101113Z-abc" / "controller.controller.logs.txt")
    paths = process_log_paths(cfg, "worker_1")
    assert paths is not None
    base = tmp_path / "job-20260515T101113Z-abc" / "host_0.worker_1"
    assert (paths.logs, paths.stdout, paths.stderr) == tuple(f"{base}.{s}.txt" for s in ("logs", "stdout", "stderr"))

    flat = LoggingConfig(job_path_template=str(tmp_path / "{createdAt}.{jobId}.{host}.{role}"))
    flat = flat.withContext({LoggingKey.jobId: "abc", LoggingKey.createdAt: "20260515T101113Z", LoggingKey.host: "host_1"})
    paths = process_log_paths(flat, "executor")
    assert paths is not None
    assert paths.logs == str(tmp_path / "20260515T101113Z.abc.host_1.executor.logs.txt")


def test_process_log_paths_missing_key(tmp_path: Path) -> None:
    cfg = LoggingConfig(job_path_template=str(tmp_path / "{jobId}.{host}.{role}"))
    with pytest.raises(LoggingContextMissing):
        process_log_paths(cfg, "controller")
    with pytest.raises(LoggingContextMissing):
        process_log_paths(cfg.withContext({LoggingKey.host: "h"}), "controller")


def test_process_log_paths_creates_directories(tmp_path: Path) -> None:
    cfg = LoggingConfig(job_path_template=str(tmp_path / "a" / "b" / "{host}.{role}")).withContext({LoggingKey.host: "host_0"})
    assert process_log_paths(cfg, "controller") is not None
    assert (tmp_path / "a" / "b").is_dir()
    assert process_log_paths(cfg, "executor") is not None


def test_process_log_paths_none() -> None:
    assert process_log_paths(LoggingConfig(), "controller") is None


def test_gateway_log_paths(tmp_path: Path) -> None:
    cfg = LoggingConfig(gateway_path_template=str(tmp_path / "gw" / "gateway-{createdAt}"))
    with pytest.raises(LoggingContextMissing):
        gateway_log_paths(cfg)
    paths = gateway_log_paths(cfg.withContext({LoggingKey.createdAt: "20260515T101000Z"}))
    assert paths is not None
    assert paths.logs == str(tmp_path / "gw" / "gateway-20260515T101000Z.logs.txt")
    assert (tmp_path / "gw").is_dir()


def test_gateway_log_paths_fixed_and_none(tmp_path: Path) -> None:
    cfg = LoggingConfig(gateway_path_template=str(tmp_path / "fixed"))
    paths = gateway_log_paths(cfg)
    assert paths is not None
    assert paths.logs == str(tmp_path / "fixed.logs.txt")
    assert gateway_log_paths(LoggingConfig()) is None


def test_with_context() -> None:
    cfg = LoggingConfig()
    updated = cfg.withContext({LoggingKey.jobId: "a"}).withContext({LoggingKey.host: "host_0"})
    assert updated.context == {"jobId": "a", "host": "host_0"}
    assert cfg.context == {}
    with pytest.raises(ValueError):
        cfg.withContext({"unknown": "x"})  # ty: ignore[invalid-argument-type]


def test_created_at_token() -> None:
    assert created_at_token(dt.datetime(2026, 5, 15, 10, 10, 0, tzinfo=dt.timezone.utc)) == "20260515T101000Z"
