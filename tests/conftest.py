"""Compile and run C sources in the DOS emulator."""

from pathlib import Path

import pytest

from uc386 import main
from uc386.dos_emu import assemble_and_run

INCLUDE = Path(main.__file__).parent / "lib/include"


@pytest.fixture
def execute(tmp_path):
    pytest.importorskip("unicorn")

    def run(*texts, flags=(), expected="", **kwargs):
        files = []
        for i, text in enumerate(texts):
            path = tmp_path / f"file{i}.c"
            path.write_text(text)
            files.append(str(path))
        asm = tmp_path / "out.asm"
        assert main.main(["-I", str(INCLUDE), *flags, *files, "-o", str(asm)]) == 0
        result = assemble_and_run(asm, bundle_libc=False, **kwargs)
        assert not result.error, result.error
        assert result.exit_code == 0, result.stdout
        assert result.stdout.replace("\r\n", "\n") == expected
        return asm.read_text()

    return run
