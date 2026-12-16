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

"""The magi_compiler logger must follow the host application's logging configuration.

Import order only matters on the first import, so each case runs in its own process.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

_HOST_FORMAT = "HOST %(name)s %(levelname)s %(filename)s %(message)s"

_ROOT_BEFORE_IMPORT = f"""
import logging, sys
logging.basicConfig(stream=sys.stdout, format="{_HOST_FORMAT}", level=logging.INFO)
from magi_compiler.utils import magi_logger
magi_logger.info("hello")
"""

_ROOT_AFTER_IMPORT = f"""
import logging, sys
from magi_compiler.utils import magi_logger
logging.basicConfig(stream=sys.stdout, format="{_HOST_FORMAT}", level=logging.INFO)
magi_logger.info("hello")
"""

_HOST_HANDLER_BEFORE_IMPORT = f"""
import logging, sys
host = logging.getLogger("magi_compiler")
host.propagate = False
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("{_HOST_FORMAT}"))
host.addHandler(handler)
from magi_compiler.utils import magi_logger
magi_logger.info("hello")
"""

_NOTHING_CONFIGURED = """
from magi_compiler.utils import magi_logger
magi_logger.info("hello")
"""


def _run(tmp_path: Path, source: str) -> subprocess.CompletedProcess:
    script = tmp_path / "case.py"
    script.write_text(textwrap.dedent(source))
    env = {**os.environ, "MAGI_LOGGING_LEVEL": "INFO"}
    return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, check=True)


def test_root_handler_set_before_import_receives_the_records(tmp_path: Path) -> None:
    result = _run(tmp_path, _ROOT_BEFORE_IMPORT)
    assert result.stdout.splitlines() == ["HOST magi_compiler INFO case.py hello"]
    assert result.stderr == ""


def test_root_handler_set_after_import_receives_the_records(tmp_path: Path) -> None:
    result = _run(tmp_path, _ROOT_AFTER_IMPORT)
    assert result.stdout.splitlines() == ["HOST magi_compiler INFO case.py hello"]
    assert result.stderr == ""


def test_handler_on_the_magi_compiler_logger_is_kept(tmp_path: Path) -> None:
    result = _run(tmp_path, _HOST_HANDLER_BEFORE_IMPORT)
    assert result.stdout.splitlines() == ["HOST magi_compiler INFO case.py hello"]
    assert result.stderr == ""


def test_without_host_logging_records_go_to_stderr_in_the_magi_format(tmp_path: Path) -> None:
    result = _run(tmp_path, _NOTHING_CONFIGURED)
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].endswith("[Rank 0] hello")
    assert "INFO" in lines[0]
