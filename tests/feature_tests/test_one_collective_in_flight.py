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

"""``one_collective_in_flight`` on a synthetic snode list, Inductor's predicates stubbed by kind."""

from types import SimpleNamespace

from magi_compiler.passes import snode_utils


class FakeSnode:
    def __init__(self, name, kind, reads=()):
        self.name, self.kind = name, kind
        self.read_writes = SimpleNamespace(reads=[SimpleNamespace(name=r) for r in reads])

    def get_buffer_names(self):
        return {self.name}


def stub_kinds(monkeypatch):
    monkeypatch.setattr(snode_utils, "contains_collective", lambda s: s.kind == "comm")
    monkeypatch.setattr(snode_utils, "contains_wait", lambda s: s.kind == "wait")
    monkeypatch.setattr(snode_utils, "is_multi_output", lambda s: s.kind == "unpack")
    monkeypatch.setattr(snode_utils, "issues_opaque_collective", lambda s: s.kind == "opaque_comm")


def test_a_wait_moves_ahead_of_the_next_collective_and_no_further(monkeypatch):
    stub_kinds(monkeypatch)
    a2a, gather, mm = FakeSnode("a2a", "comm"), FakeSnode("gather", "comm"), FakeSnode("mm", "compute")
    # A wait on a collective launched by an earlier graph has nothing to drain and stays put.
    upstream_wait = FakeSnode("upstream_wait", "wait", ["graph_input"])
    order = [
        a2a,
        gather,
        mm,
        upstream_wait,
        FakeSnode("a2a_wait", "wait", ["a2a"]),
        FakeSnode("gather_wait", "wait", ["gather"]),
    ]
    # a2a's wait moves ahead of gather, so the two are never in flight together; gather's stays behind mm, which
    # goes on hiding it.
    assert [s.name for s in snode_utils.one_collective_in_flight(order)] == [
        "a2a",
        "a2a_wait",
        "gather",
        "mm",
        "upstream_wait",
        "gather_wait",
    ]


def test_a_wait_the_collectives_result_reaches_through_an_unpack_is_drained_too(monkeypatch):
    stub_kinds(monkeypatch)
    # A custom collective hands its result to its wait through a MultiOutput, so the wait never names the collective.
    order = [
        FakeSnode("a2a", "comm"),
        FakeSnode("gather", "comm"),
        FakeSnode("a2a_unpack", "unpack", ["a2a"]),
        FakeSnode("a2a_wait", "wait", ["a2a_unpack"]),
    ]
    # Matching the wait by the collective's own buffer would miss it and leave both collectives in flight.
    assert [s.name for s in snode_utils.one_collective_in_flight(order)] == [
        "a2a",
        "a2a_unpack",
        "a2a_wait",
        "gather",
    ]


def test_a_custom_op_that_collectives_inside_its_body_drains_the_ones_in_flight(monkeypatch):
    stub_kinds(monkeypatch)
    # The scheduler sees a plain fallback kernel, so only its ``issues_collective`` registration says the gather
    # must not still be running when it talks to its peers.
    order = [
        FakeSnode("gather", "comm"),
        FakeSnode("attn_a2a", "opaque_comm", ["gather"]),
        FakeSnode("gather_wait", "wait", ["gather"]),
    ]
    assert [s.name for s in snode_utils.one_collective_in_flight(order)] == [
        "gather",
        "gather_wait",
        "attn_a2a",
    ]
