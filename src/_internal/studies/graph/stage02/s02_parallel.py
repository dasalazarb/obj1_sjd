"""Bounded, ordered process execution for independent Graph02 calculations."""
import os
import resource
from time import process_time

from joblib import Parallel, delayed, parallel_backend

_TASK_CPU = 0.0
_WORKER_RSS = 0


def resolve_workers(requested=None, *, auto=False):
    """Respect both the scheduler allocation and actual CPU affinity."""
    affinity = len(os.sched_getaffinity(0))
    allocated = int(os.environ.get('SLURM_CPUS_PER_TASK', affinity))
    available = max(1, min(affinity, allocated))
    if requested is None:
        requested = available if auto and 'SLURM_CPUS_PER_TASK' in os.environ else 1
    if int(requested) < 1:
        raise ValueError('GRAPH02_WORKERS_MUST_BE_POSITIVE')
    return min(int(requested), available)


def reset_worker_usage():
    global _TASK_CPU, _WORKER_RSS
    _TASK_CPU, _WORKER_RSS = 0.0, 0


def worker_usage():
    """Measured worker task CPU and maximum individual worker RSS, not job RSS."""
    return _TASK_CPU, _WORKER_RSS


def _timed_call(function, item):
    start = process_time()
    result = function(item)
    return result, process_time() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def ordered_map(function, items, workers=1, *, bounded=False):
    """Independent workers return results; only the parent aggregates/publishes."""
    global _TASK_CPU, _WORKER_RSS
    items = list(items)
    n_jobs = min(resolve_workers(workers), len(items))
    if n_jobs <= 1:
        yield from map(function, items)
        return
    # A spawned process is safer than forking an initialized BLAS runtime.
    # No automatic memmap of clinical arrays into shared temporary storage.
    with parallel_backend('loky', inner_max_num_threads=1):
        # Reuse the pool across bounded batches (also compatible with joblib 1.2).
        # Avoid accumulating every large result in the parallel executor.
        size = 2*n_jobs if bounded else len(items)
        with Parallel(n_jobs=n_jobs,max_nbytes=None,pre_dispatch='n_jobs') as parallel:
            for offset in range(0,len(items),size):
                results = parallel(delayed(_timed_call)(function,item)
                                   for item in items[offset:offset+size])
                for result,cpu,rss in results:
                    _TASK_CPU += cpu
                    _WORKER_RSS = max(_WORKER_RSS,rss)
                    yield result
