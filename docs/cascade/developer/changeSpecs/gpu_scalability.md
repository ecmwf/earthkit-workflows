# Context
Thoughts about GPU utilization on a k8s cluster, and how it interplays with the current gateway-controller design.
Assumes basic k8s deployment is already supported, which is not true at the moment -- see [known obstacles](./kubernetes_deployment.md).

# Idea
I'm now thinking whether it would make sense to use some long running inference service like KServe, eg in the multi host k8s deployments.
So the anemoi-inference task would not be about "select a gpu worker, load model there, run inference, output" but instead "send a request to a service and await it"

It would have some advantages, such as lower latency, in case most people would use the same model / smaller set of models.

It would perhaps be better for resource allocation -- our current design requires allocation of workers for the whole duration of the job.
Say we had one gpu in total on the cluster but 20 cpus, and 7 people would submit a job at the same time.
In the current design, they would have to be completely serialized, meaning initial condition fetch of one job would have to wait for complete finish of another job.
But if we switched to the service approach, they can all start concurrently, truly bottlenecking on the service itself only (which is valid).

We would probably not oversubscribe -- the gateway could be "when an inference-needing job arrives, check whether inference service is running, and if not start it concurrently; and shut it down when idleness expected".

It would have multiple some tho:
1. It restrics opportunistic gpu usage.
Say a job is inference + products, and some products would speed up when on gpu but is not a must have.
In the current design, one gpu-enhanceable product stays on the same worker and benefits from gashme, but others fan out on cpu.
In the inference-service model, everything cpus.
2. It robs the scheduler of visibility -- it would not see what other schedulers are about to do, but they share a resource together.

Possibly, both could be overcome, at the cost of a substantial redesign, of gateway and controller fusing.
There would be one controller-scheduler for all currently ongoing jobs, ie, everything would be one dynamic job.
Then there would be no need for a dedicated inference service, but in an extension to already discussed idea of scheduler being venv-aware, it could basically flag a certain worker as "holds torch + model venv".
The scheduler could then dynamically decide whether to transfer an inference's result to another worker to do products there and continue with interence-themed task on that worker (keeping weights in memory), *or* evict the weights and keeping the output and continue with a product on the worker's GPU -- whatever is better for the remaining schedule.
The current scheduler can already operate on jobs decomposed into connectivity components, and while a single component is not assumed to change, implementing a new component addition while a job is already in progress would not be inconceivable.

There would be another advantage -- we would support fairness in a better way, utilize more, and we could support priority better.
Current design, when workers already allocated, cannot take them away, even if they are idle.
When redone, the scheduler would see all jobs and all workers at once, and it could dynamically move workers between jobs.
We already support moving workers between components, but we do it only when a component is fully scheduled -- that gives us utilization without any extra work.
Adding priority would require implementing a new signal which would then be incorporated into scheduler decision making.

# Conflict
This current design came with primarily Slurm in mind, which itself is batch oriented in its allocations.
The question is then, should we orient future development of Cascade to be primarily Slurm-friendly, or would we re-orient to k8s?
In principle, we can support both -- we would need to introduce a notion of "job group" which would be the scheduler/controller sharing primitive, and add something like `job_group_id` to the new job request for gateway, it would then know whether to spawn a new one (on Slurm) or attach to an existing one (on K8s).

_Addendum_: turns out, after spending 30 seconds googling, that Slurm can dynamically resize jobs as well, hence the new Gateway-Controller would own all jobs at once, and have deployment-specific implementation of the "addComponent", "requestNode", "freeNode" API. And after a few minutes of more thinking, I think we should leave the "slurm job per cascade job" in favour of "slurm job per single worker", and have cascade jobs communicate across slurm jobs.

# Another option: two-level scheduling with a resource broker
Fusing the gateway and controller recovers visibility, opportunistic GPU usage and fairness, at the cost of a substantial redesign: a multi-job schedule, context and checkpoint state, and a single point of failure with a blast radius that spans all jobs.
Looking at what the two sides of the fusion actually need, the core tension is that two different timescales are tied to a job's lifetime today: fungible compute capacity (CPU, GPU, RAM) and sticky warm state (loaded model weights, venvs, shm datasets).

A middle ground builds directly on the addendum's `requestNode` / `freeNode` boundary.
Keep cascade's existing per-job controller -- each job owns its own DAG, lookahead and task fusing -- and introduce a thin, DAG-agnostic **resource broker** in the gateway layer below it.
The broker grants short, revocable leases of workers to jobs as demand shifts -- so a single worker can run tasks from different jobs over time, switching jobs at `TaskSequence` boundaries -- while each job's controller schedules tasks onto whichever workers are currently leased to it.

## Leaseable slots
The broker deals in three notions:

- **Slot**: a worker with fixed hardware (`host`, `gpu`, `memory`), a `valid_until` timestamp (walltime or eviction deadline), a *resident cache inventory* of content-addressed prerequisite keys across memory tiers (GPU RAM, host shm, local disk), and any sticky *taints* left by libraries that mutate global process state (eg CUDA contexts or memory arenas) until restart.
- **Demand**: `hard` constraints (required hardware, optional atomic gang size `N`, optional `trust_domain`), `prefer` weighted prerequisite and hardware hints (eg a model weight key, environment key, upstream dataset key, or a soft `gpu:1`), and a `priority` (naming TBD).
- **Lease**: a revocable grant of a Slot (or an atomic gang) to a per-job controller, checked and renewed at scheduled-unit (`TaskSequence`) boundaries (not mid-fused sequence or mid-generator). Combined with deadline-aware task admission (not starting tasks unlikely to finish before `valid_until`) and normal retry on abrupt interruption, one mechanism covers priority recall, HPC pilot-job draining before walltime expiry, and Kubernetes node preemption.

## Tags as data prerequisites
Warm tags (venvs, model weights, shm datasets) are data prerequisites in disguise.
Using content-addressed keys unifies data locality, venv reuse and model weight residency under one rule -- "place work where its heaviest prerequisites are resident" -- without teaching the broker about torch, venvs or individual models.

## How this covers the scenarios above
- *Warm model weights*: repeated inference demands keep matching the same warm GPU Slot, giving actor / KServe-like weight reuse without a dedicated service. When traffic stops, the Slot naturally serves other work.
- *Opportunistic GPU products*: `hard={cpu:1}`, `prefer={gpu:1, <output_key>}` uses an idle GPU Slot (extending the lease if no higher priority GPU demand waits), and yields cleanly at the next `TaskSequence` boundary if inference arrives.
- *Slurm and Kubernetes*: one broker over a thin deployment-specific slot-spawning interface (pods on k8s, single-worker jobs via `troika` on slurm -- just spawn, observe, stop).

## Explicit vs. inferred prerequisites
What `cascade` handles today versus what is missing:

- Upstream DAG datasets are already known to cascade's per-job controller and can become prerequisite hints automatically. For Python environments (`TaskDefinition.environment`), it is still open whether to resolve and key full environments upfront or keep building them lazily on workers via `PackagesEnv.extend()` -- see [python_environments.md](./python_environments.md).
- Today cascade has no dedicated mechanism to retain hidden heavy prerequisites such as model weights, or to reuse cached worker state across jobs. In worker RAM (`executor/runner/memory.py`, `entrypoint.py`), `pretask_flush=True` drops only locally produced (non-shm) outputs not needed by the very next `TaskSequence` (an "age-1 cache"), while shm-fetched inputs (`self.bufs`) remain cached until `DatasetPurge`; checkpoints (`executor/checkpoints.py`) persist datasets to the filesystem. When an autoregressive model runs as a generator task loading weights internally, those weights stay opaque to the runtime.
- Retaining heavy hidden prerequisites (such as a `torch.load` inside user code) across tasks or jobs therefore requires lifting them into an explicit read-only cached artifact that the worker runtime can key and keep.
- Volatile cache residency stays runtime-managed and evictable; durable persistence (final outputs, checkpoints) stays explicit.

## Remaining hard problems
Leases and hashes alone do not solve these:

- *Memory eviction and allocation*: content hashes avoid key collisions, but Slots still need eviction to avoid OOM. Cascade already manages `/dev/shm` with disk page-out (`shm/dataset.py`), whereas worker RAM and GPU VRAM are largely unmanaged today. In VRAM this resembles both cache replacement and dynamic memory allocation (fragmentation); keeping cached GPU state coarse-grained (eg evicting whole resident models) avoids building a custom GPU allocator.
- *Cross-tenant isolation and worker taints*: a hash is not a process-level security boundary if arbitrary Python code shares a worker or `/dev/shm`. Ephemeral task state must be cleared between leases, sticky library state can be tracked via worker taints (forcing a restart before incompatible tasks run), and hard security boundaries require a `hard` `trust_domain` constraint so that untrusted tenants never share a Slot.

## Brief Thoughts (Vojta)
- One big advantage this has is that it will scale better -- one controller for all jobs will increase latency overall, especially if there is a data transfer to controller (which we dont want in general -- this would make flaws thereof even more visible) or large preschedule.
- Another big advantage is that it would be faster to deliver, while not preventing us going the "one scheduler" way fully. It could be seen as refactoring *some* responsibilities of the current per-job controller into one central -- and we could factor out others in the future.
- There is a big conceptual disadvantage of cooperative versus uncooperative scheduling. It will be unclear, in many situations, how long a lease should be. A single scheduler does not care as it can adjust the lease length as needed (prolong or gracefully terminate), but here we cannot know, hence, in the bad case, we either oversubscribe or need to evict suboptimally.
- Another big disadvantage is that fractional allocation becomes impossible / impractical. With a single scheduler, we can have a worker compute for one job while retaining in its cashme/gashme datasets for other jobs. That allows then a performant return of that worker back to other jobs, without flushes and re-reads.
- What I think would be the right fusion is that we will have multi tier scheduling (for latency reasons), but in a hiearchic fashion -- top-level scheduler will be aware of all DAGs and manage resource allocation, but individual worker-task placement will be handled by per-job controller. The per-job controllers will report all events to the top scheduler, and it will be able to adjust allocations. There is currently a certain flaw in cashme, which is not being aware of the DAG, and can end up trashing datasets (say a Task needs datasets 1 and 2, with 1 not being loaded and 2 being loaded; the Worker sends Load 1 which may end up flushing 2)... or maybe deadlocking, not sure. What we should start with is a rough top down sketch of the final architecture, and then start working from the bottom, replacing components with their improved counterparts whose modular API would support both the state at the moment and the final state. Cashme is too job-unaware for performing optimally -- when I realized that, I was not sure if the right place to fix is to make scheduler cashme-aware, or cashme schedule-aware. With our tiered hierarchy, I think the rigth answer is both, ie, cashme would be responsible for the paging decisions still, but would additionally know which dataset sets does a task need, and the scheduler hierarchies would be aware of the page out events or something like that. Going further up, the executor-worker is too job-tied to perform optimally, ie, it does not allow being assigned to a different job without restart, or even fractional allocations. Etc.
