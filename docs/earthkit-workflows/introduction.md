Introduction
============

earthkit-workflows provides a declarative language for constructing task graphs, and the accompanying backend objects the graph operations act on.
Execution is delegated to Cascade, a separate workflow engine.

Fluent
------

The function cascading API for constructing graphs consists low level methods such as:
- ``reduce``
- ``join`` 
- ``broadcast``
- ``expand``
- ``transform``
- ``map``
- ``flatten``

which operate on the array of nodes in the graph, creating new nodes, and return another action object. 

The figure below shows a ``Action.reduce`` operation on a three-dimensional array of nodes over the `parameter`
dimension, which returns ``Action`` containing a two-dimensional array of nodes on the right-hand side.
<center>
<img src="reduce.png" width="400"/>
</center>

Most of the methods require a ``Callable`` which specifies the function to be applied on the array of nodes. For example, for ``Action.reduce`` the signature is 
```python
def reduce(self, payload: Callable, dim: str = "") -> "Action":
```
where an example could be 
```python
payload = lambda x, y, z: x**2 + y**2 + z**2
```
applied across the `parameter` dimension.


The ``fluent`` module provides a ``from_source`` method for creating the initial node array by specifying an array of functions. For example to create a single node that opens a xarray dataset
```python
import xarray as xr 
import functools
from earthkit.workflows.fluent import from_source

func = functools.partial(xr.open_dataset, "/path/to/dataset")
initial_action = from_source(func)
```
To create multiple nodes, supply an array of functions to be executed in each node, and optionally dims and coordinates for labelling the axis of the node array. For example, 
```python
import numpy as np 
import functools
from earthkit.workflows.fluent import from_source

func = functools.partial(np.random.rand, 2, 3)
initial_action = from_source(np.full((2, 2), func), dims=["x", "y"])
```
In this case, `initial_action` would contain a (2, 2) array of nodes with dimension "x" and "y", each containing (2, 3) random numpy array. 

One can then construct a graph from this point using the function cascading API:
```python
from earthkit.workflows.fluent import from_source

graph = (
    from_source(np.full((2, 2), func), dims=["x", "y"])
    .mean("x")
    .min("y")
    .expand("z", internal_dim=1, dim_size=3, axis=0)
    .map([lambda x, a=a: x * a for a in range(1, 4)])
    .graph()
)
```

Execution
---------

A graph is converted to a Cascade job with ``earthkit.workflows.compilers.graph2job``, which is then submitted to Cascade for scheduling and execution:
```python
from cascade.low.core import JobInstanceRich, TaskId
from cascade.main import run_locally
from earthkit.workflows.compilers import graph2job

job = graph2job(graph)
# only the declared external outputs are returned, here all outputs of the sinks
job.ext_outputs = [dataset for sink in graph.sinks for dataset in job.outputs_of(TaskId(sink.name))]
outputs = run_locally(JobInstanceRich(jobInstance=job, checkpointSpec=None), hosts=1, workers=2)
```
When run as a script, wrap the execution in an ``if __name__ == "__main__":`` block, as Cascade starts subprocesses.
Cascade is a separate component of this package. Its scheduling, executors, and deployment modes are described in ``docs/cascade``.

Graphs can be visualised with ``earthkit.workflows.graph.graphviz.render_graph(graph, ...)``, which requires the ``graphviz`` package.
