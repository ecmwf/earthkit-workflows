"""Simplified interface for job submission"""

import random
from typing import Any

from cascade.main import run_locally
from cascade.low.core import DatasetId, JobInstance, JobInstanceRich


def run_job(job: JobInstance) -> dict[DatasetId, Any]:
    return run_locally(
        JobInstanceRich(jobInstance=job, checkpointSpec=None),
        hosts=1,
        workers=3,
        portBase=12345 + random.randint(0, 100),
    )
