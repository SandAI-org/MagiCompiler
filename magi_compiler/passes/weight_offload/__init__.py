# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compile-time CPU offload of model weights.

What a weight looks like in the graph is a ``WeightSource`` --
``PlainParamSource`` for an unsharded model, ``FsdpShardSource`` for a
SimpleFSDP one.  Everything else -- the host weight store, the ``magi::h2d_load``
splice, the placement pass -- is written once against that.

Layout, in the order a compile meets it:

* ``weight_lifecycle`` -- model materialization, host handoff, and device residency.
* ``deferred_materialization`` -- copy deferred weights once compilation has picked the residents.
* ``graph/``      -- FX weight pipeline: bind parked weights, splice loads in.
* ``schedule/``   -- Inductor scheduler pass: place each load, buy residency;
  ``fx_hoist`` places loads in FX order for the eager backend.
* ``cache/``      -- host-slot sidecar next to the piecewise compile cache.
* ``runtime/``    -- what the compiled graph calls: host weight slots, the pinned slab pool, ``magi::h2d_load``,
  and ``magi::link_*``, which queues NCCL collectives on a shared link stream.
"""

from .cache.offload_cache import OffloadCache
from .deferred_materialization import classify_deferred_host_weight_sharing, materialize_deferred_host_weights
from .graph.bind import bind_host_slots_to_graph, insert_h2d_loads
from .graph.weight_source import FsdpShardSource, PlainParamSource
from .node_meta import is_host_offloaded
from .runtime.host_weights import get_global_host_weight_store
from .schedule.collective_routing import RouteCollectivesToLinkStream, route_collectives_to_link_stream_in_fx
from .schedule.fx_hoist import hoist_h2d_loads_in_fx
from .schedule.h2d_reorder import H2dLoadReorder
from .weight_lifecycle import handoff_host_weights_if_pending, install_host_first_hooks

__all__ = [
    "bind_host_slots_to_graph",
    "classify_deferred_host_weight_sharing",
    "insert_h2d_loads",
    "OffloadCache",
    "H2dLoadReorder",
    "hoist_h2d_loads_in_fx",
    "RouteCollectivesToLinkStream",
    "route_collectives_to_link_stream_in_fx",
    "FsdpShardSource",
    "PlainParamSource",
    "get_global_host_weight_store",
    "handoff_host_weights_if_pending",
    "install_host_first_hooks",
    "is_host_offloaded",
    "materialize_deferred_host_weights",
]
