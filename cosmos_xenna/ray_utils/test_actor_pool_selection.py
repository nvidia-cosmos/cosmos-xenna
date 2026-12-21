# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Worker selection and locality metrics for the actor pool."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cosmos_xenna.ray_utils.actor_pool import ActorPool, Task, _WorkerGroup, _WorkerGroupState
from cosmos_xenna.utils import python_log


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize(
    ("origin", "expected", "affinity"),
    [("a", "first", "local"), ("b", "remote", "local"), ("c", "remote", "remote"), (None, "remote", "remote")],
)
def test_worker_selection(
    monkeypatch: pytest.MonkeyPatch, trace: bool, origin: str | None, expected: str, affinity: str
) -> None:
    pool = object.__new__(ActorPool)
    pool._name = "selection"
    pool._metrics_schedule_task_count = Mock()
    pool._worker_groups = {}
    pool._ready_actors = {}
    for name, node, used, free in [
        ("full", "a", 0, 0),
        ("first", "a", 1, 1),
        ("tie", "a", 1, 1),
        ("remote", "b", 0, 1),
    ]:
        group = SimpleNamespace(id=name, allocations=[SimpleNamespace(node=node)])
        pool._worker_groups[name] = _WorkerGroup(group, {name}, _WorkerGroupState.READY, None)
        pool._ready_actors[name] = SimpleNamespace(num_empty_slots=free, num_used_slots=used)

    monkeypatch.setattr(python_log, "is_trace_enabled", lambda _: trace)
    log = Mock()
    monkeypatch.setattr(python_log, "trace", log)
    selected = pool._pick_worker_group_for_task(Task(task_data=[], origin_node_id=origin))

    assert selected == expected
    pool._metrics_schedule_task_count.inc.assert_called_once_with(tags={"stage": "selection", "affinity": affinity})
    if trace:
        assert any(f"Selected: Worker group {expected}" in call.args[0] for call in log.call_args_list)
    else:
        log.assert_not_called()
