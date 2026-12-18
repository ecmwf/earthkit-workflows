# (C) Copyright 2026- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Helpers shared by the gateway and the worker venv setup for bootstrapping earthkit-workflows."""

import importlib.metadata
import logging

from cascade.low.serde import json_loads

logger = logging.getLogger(__name__)


def earthkit_install_spec() -> str:
    """Returns the install spec for earthkit-workflows suitable for uv pip install.

    For editable/source installs (dev mode) or local paths (.whl copied by
    the gateway), uses the local source path directly. Otherwise, pins to
    the currently installed version.
    """
    ek_version = importlib.metadata.version("earthkit-workflows")
    try:
        dist = importlib.metadata.distribution("earthkit-workflows")
        direct_url_text = dist.read_text("direct_url.json")
        if direct_url_text:
            info = json_loads(direct_url_text)
            url = info.get("url", "")
            if url.startswith("file://"):
                # NOTE this covers two+ scenarios:
                # and info.get("dir_info", {}).get("editable", False): # editable install
                # and 'archive_info' in info and url.endswith('whl'): # locally provided wheel
                path = url[len("file://") :]
                logger.debug(f"earthkit-workflows is file install at {path}")
                return path
    except Exception as e:
        logger.debug(f"could not read direct_url.json for earthkit-workflows: {repr(e)}")
    return f"earthkit-workflows=={ek_version}"
