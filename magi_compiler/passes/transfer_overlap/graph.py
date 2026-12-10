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

"""The node order an overlap pass reads, indexed once.

Every question a placement asks of the graph -- who reads this buffer, where
may this group legally go, is the rebuilt order still topological -- is asked
against REAL data dependencies only.  Inductor's fake ``WeakDep`` edges order
collectives on the comm stream; they are advisory, and the passes exist to
cross them (see ``SnodeGraph.earliest_legal_index``).

``TransferGraph`` is what ``OverlapPass.run`` asks: ``SnodeGraph`` answers it for
Inductor's scheduler nodes, ``EagerGraph`` for an eager FX piece Inductor never lowers.
Both derive the dependency walks from a few per-node primitives in ``DependencyGraph``.
"""

from __future__ import annotations

import operator
from collections import defaultdict
from typing import Callable, Iterable, Iterator, Mapping, Protocol

import torch.fx as fx
from torch._inductor.comms import _is_fake_dep
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.utils import contains_wait
from torch.multiprocessing.reductions import StorageWeakRef

from magi_compiler.utils import magi_logger

from ..eager_utils import WAIT_TENSOR, eager_link_collective_op, issues_eager_collective, traced_tensor
from ..snode_utils import is_multi_output
from ..snode_utils import issues_comm as snode_issues_comm
from ..snode_utils import link_collective_node
from .cost import EagerCostView, SnodeCostView

UserClassifier = Callable[[object], "tuple[str | None, bool]"]


class TransferGraph(Protocol):
    """The questions a transfer placement asks of a graph, whatever its nodes are."""

    order: list
    """The nodes in program order; ``commit_order`` rewrites it in place."""
    original_index_by_node: dict
    """Each node's index in ``order`` as first built: the index space every placement is computed in."""

    def cost_view(self, runtime_ns_fn):
        """``runtime_ns_fn`` (node -> ns) on these nodes' compute time axis, as ``SnodeCostView`` for snodes."""

    # -- reading dependencies: where a transfer may go -------------------------
    def waits_of(self, node) -> list:
        """The waits on ``node``'s result, in program order."""

    def is_link_collective(self, node) -> bool:
        """Whether ``node`` launches a collective that can queue on a shared link stream."""

    def earliest_legal_index(self, moving_nodes) -> int:
        """First index after every producer the moving nodes read, outside themselves."""

    def last_user_index(self, moving_nodes, waits) -> int:
        """The last node still reading what the moving nodes or their waits produce."""

    # -- writing the order: apply the placement --------------------------------
    def is_topological_order(self, new_order: list) -> bool:
        """Whether every producer still precedes its readers in ``new_order``."""

    def commit_order(self, new_order: list) -> None:
        """Make ``new_order`` the order the graph runs in."""


class DependencyGraph:
    """What ``SnodeGraph`` and ``EagerGraph`` answer the same way, from a few per-node primitives.

    A subclass sets ``order``, ``original_index_by_node`` and ``first_movable_index``,
    and says which node produces each value a node reads (``data_producers``), which
    nodes read a node's result (``readers_of``), and which nodes are waits, unpacks
    or communication.
    """

    order: list
    original_index_by_node: dict
    first_movable_index = 0  # no node moves above this index

    # -- primitives -------------------------------------------------------------
    def data_producers(self, node) -> Iterator:
        """The producer of each value ``node`` really reads; None for a graph input."""
        raise NotImplementedError

    def readers_of(self, node) -> Iterable:
        """The nodes that really read ``node``'s result."""
        raise NotImplementedError

    def is_wait(self, node) -> bool:
        raise NotImplementedError

    def is_unpack(self, node) -> bool:
        """Whether ``node`` picks one result out of a multi-output node."""
        raise NotImplementedError

    def issues_comm(self, node) -> bool:
        """Whether ``node`` exchanges bytes with peer GPUs; a host-to-device load does not."""
        raise NotImplementedError

    # -- shared answers ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.order)

    def _sort_by_graph_order(self, nodes: Iterable) -> list:
        return sorted(nodes, key=self.original_index_by_node.__getitem__)

    def unpacks_of(self, node) -> list:
        """The unpacks ``node``'s result reaches its readers through, in program order."""
        return self._sort_by_graph_order(u for u in self.readers_of(node) if self.is_unpack(u))

    def waits_of(self, node) -> list:
        """The waits on ``node``'s result, directly or through its unpacks, in program order."""
        readers = {u for source in (node, *self.unpacks_of(node)) for u in self.readers_of(source)}
        return self._sort_by_graph_order(u for u in readers if self.is_wait(u))

    def movable_prep_nodes(self, moving_nodes: Iterable) -> list:
        """Upstream shard prep that may move with a transfer, in program order.

        Prep reads only graph inputs or other prep: H2D loads and their waits,
        casts, pads.  A real collective is not prep; it has a plan of its own.
        A producer left out raises the transfer's legal floor instead.
        """
        members = set(moving_nodes)
        pending_nodes = list(members)
        reachable_producers: set = set()
        while pending_nodes:
            for producer in self.data_producers(pending_nodes.pop()):
                if producer is None or producer in members or producer in reachable_producers:
                    continue
                if self.issues_comm(producer):
                    continue
                reachable_producers.add(producer)
                pending_nodes.append(producer)

        # Program order, so every producer is classified before its consumers and
        # one pass settles the cascade of a dropped node's dependents.
        movable_prep_nodes: set = set()
        for node in self._sort_by_graph_order(reachable_producers):
            producers = self.data_producers(node)
            if all(producer is None or producer is node or producer in movable_prep_nodes for producer in producers):
                movable_prep_nodes.add(node)
        return self._sort_by_graph_order(movable_prep_nodes)

    def earliest_legal_index(self, moving_nodes: Iterable, *, ignored_producers: Iterable = ()) -> int:
        """First boundary after external data producers, excluding ``ignored_producers``."""
        moving_nodes = list(moving_nodes)
        excluded_nodes = set(moving_nodes) | set(ignored_producers)
        earliest_index = self.first_movable_index
        for node in moving_nodes:
            for producer in self.data_producers(node):
                if producer is None or producer in excluded_nodes:
                    continue
                earliest_index = max(earliest_index, self.original_index_by_node[producer] + 1)
        return earliest_index

    def is_topological_order(self, new_order: list) -> bool:
        """Whether every real producer still precedes its readers in ``new_order``."""
        new_index_by_node = {node: index for index, node in enumerate(new_order)}
        for node in new_order:
            # A fused snode may name its own internal buffers, so a node is never its own late producer.
            late_producers = [
                producer
                for producer in self.data_producers(node)
                if producer is not None
                and producer is not node
                and new_index_by_node.get(producer, -1) >= new_index_by_node[node]
            ]
            if late_producers:
                magi_logger.debug("validate fail: %r@%d reads %r", node, new_index_by_node[node], late_producers)
                return False
        return True

    def collect_classified_users(self, start: Iterable, classify: UserClassifier) -> list[tuple[str, object]]:
        """Breadth of real readers reachable from ``start``.

        ``classify(u)`` answers ``(classification, should_descend)``: a non-None
        classification records ``u`` under it, and ``should_descend`` continues
        through ``u``'s own readers.  Each reader is classified once, however
        many paths reach it.
        """
        pending_nodes = list(start)
        classified_users: list[tuple[str, object]] = []
        visited_users: set = set()
        while pending_nodes:
            for user in self.readers_of(pending_nodes.pop()):
                if user in visited_users:
                    continue
                visited_users.add(user)
                classification, should_descend = classify(user)
                if classification is not None:
                    classified_users.append((classification, user))
                if should_descend:
                    pending_nodes.append(user)
        return classified_users


class SnodeGraph(DependencyGraph):
    """``order`` plus the maps every overlap pass would otherwise rebuild."""

    def __init__(self, order: list[BaseSchedulerNode]) -> None:
        self.order = order
        self.original_index_by_node = {s: i for i, s in enumerate(order)}
        self.producer_by_buffer = {b: s for s in order for b in s.get_buffer_names()}
        # Only real data readers: fake ordering edges (WeakDep / StarDep) are left out.
        self.users_by_buffer: dict[str, set] = defaultdict(set)
        for s in order:
            for d in s.unmet_dependencies:
                if not _is_fake_dep(d):
                    self.users_by_buffer[d.name].add(s)

    def data_producers(self, snode: BaseSchedulerNode) -> Iterator[BaseSchedulerNode | None]:
        for d in snode.unmet_dependencies:
            if not _is_fake_dep(d):
                yield self.producer_by_buffer.get(d.name)

    def readers_of(self, snode: BaseSchedulerNode) -> set[BaseSchedulerNode]:
        return {u for name in snode.get_buffer_names() for u in self.users_by_buffer.get(name, ())}

    def is_wait(self, snode: BaseSchedulerNode) -> bool:
        return contains_wait(snode)

    def is_unpack(self, snode: BaseSchedulerNode) -> bool:
        return is_multi_output(snode)

    def issues_comm(self, snode: BaseSchedulerNode) -> bool:
        return snode_issues_comm(snode)

    def is_link_collective(self, snode: BaseSchedulerNode) -> bool:
        return link_collective_node(snode) is not None

    def cost_view(self, runtime_ns_fn) -> SnodeCostView:
        return SnodeCostView(runtime_ns_fn)

    def commit_order(self, new_order: list[BaseSchedulerNode]) -> None:
        self.order[:] = new_order

    def last_user_index(self, moving_nodes: list[BaseSchedulerNode], waits: list[BaseSchedulerNode]) -> int:
        """The last snode still reading what the moving nodes or their waits produce."""
        readers = {user for source in (*moving_nodes, *waits) for user in self.readers_of(source)}
        return max(self.original_index_by_node[node] for node in readers.difference(moving_nodes) | set(waits))


class EagerGraph(DependencyGraph):
    """``SnodeGraph`` for an eager FX piece; committing an order relinks its nodes and recompiles it."""

    def __init__(self, graph_module: fx.GraphModule, order: list[fx.Node] | None = None) -> None:
        """``order`` defaults to the graph's own; a planner passes the order a merge would leave."""
        self.graph_module = graph_module
        self.order = list(graph_module.graph.nodes) if order is None else list(order)
        self.original_index_by_node = {node: index for index, node in enumerate(self.order)}
        self.first_movable_index = next(
            (index for index, node in enumerate(self.order) if node.op != "placeholder"), len(self.order)
        )

    def data_producers(self, node: fx.Node) -> Iterator[fx.Node | None]:
        for producer in node.all_input_nodes:
            yield None if producer.op in ("placeholder", "get_attr") else producer

    def readers_of(self, node: fx.Node) -> Iterable[fx.Node]:
        return node.users

    def is_wait(self, node: fx.Node) -> bool:
        return node.target is WAIT_TENSOR

    def is_unpack(self, node: fx.Node) -> bool:
        return node.target is operator.getitem

    def issues_comm(self, node: fx.Node) -> bool:
        return issues_eager_collective(node)

    def is_link_collective(self, node: fx.Node) -> bool:
        return eager_link_collective_op(node) is not None

    def cost_view(self, runtime_ns_fn) -> EagerCostView:
        return EagerCostView(runtime_ns_fn)

    def last_user_index(self, moving_nodes: list[fx.Node], waits: list[fx.Node]) -> int:
        """The last node reading what the head moving node produces, through every view of its storage.

        ``waits`` goes unused: the waits read the head, so this walk already reaches them.
        """
        head = moving_nodes[0]
        storage = StorageWeakRef(traced_tensor(head).untyped_storage())
        last_index = self.original_index_by_node[head]
        pending, visited = [head], {head}
        while pending:
            users = [user for user in pending.pop().users if user not in visited]
            visited.update(users)
            last_index = max([last_index, *(self.original_index_by_node[user] for user in users)])
            pending.extend(user for user in users if _views_storage(user, storage))
        return last_index

    def commit_order(self, new_order: list[fx.Node]) -> None:
        for previous, node in zip(new_order, new_order[1:]):
            previous.append(node)
        self.order[:] = new_order
        self.graph_module.graph.lint()
        self.graph_module.recompile()


def _views_storage(node: fx.Node, storage: StorageWeakRef) -> bool:
    """Whether ``node``'s traced result is a view of ``storage``."""
    value = traced_tensor(node)
    return value is not None and StorageWeakRef(value.untyped_storage()) == storage


def rebuild_node_order(order: list, original_index_by_node: Mapping, tasks, launch_index_by_anchor: Mapping) -> list:
    """Apply every placed task in ONE stable sort.

    Launch indices are in the original index space, so incremental moves
    would shift them.  A task's moving nodes sort to ``launch_index - 0.5`` --
    just before the node originally there -- members keep their internal
    order, and everything else keeps its original index.  Tasks without a
    launch index stay put; a node moving with two tasks follows the earlier
    one (``tasks`` in program order).
    """
    launch_index_by_member: dict = {}
    for task in reversed(tasks):
        launch_index = launch_index_by_anchor.get(task.anchor)
        if launch_index is None:
            continue
        for member in task.moving_nodes:
            launch_index_by_member[member] = launch_index

    def _sort_key(node):
        original_index = original_index_by_node[node]
        launch_index = launch_index_by_member.get(node)
        if launch_index is None:
            return (original_index, 0.0)
        # Members keep their internal order through the original index.
        return (launch_index - 0.5, original_index)

    return sorted(order, key=_sort_key)
