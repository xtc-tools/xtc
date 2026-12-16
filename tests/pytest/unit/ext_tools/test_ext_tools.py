import ctypes.util
import importlib.util
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from xtc.utils import ext_tools


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
def test_import_does_not_require_openmp(
    monkeypatch: pytest.MonkeyPatch, system: str
) -> None:
    monkeypatch.setattr(ext_tools.platform, "system", lambda: system)
    monkeypatch.setattr(ext_tools.os.path, "exists", lambda _path: False)
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: None)

    # Execute a fresh module without changing the one used by other tests.
    spec = importlib.util.spec_from_file_location("ext_tools", ext_tools.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Import succeeds, but linking still requires the OpenMP runtime.
    with pytest.raises(AssertionError, match="can't find library: omp"):
        module.get_system_libs()


@pytest.mark.parametrize("search_variable", ["LD_LIBRARY_PATH", "LIBRARY_PATH"])
def test_get_library_path_uses_environment_search_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, search_variable: str
) -> None:
    library_name = "libomp.so.5"
    library = tmp_path / library_name
    library.touch()

    monkeypatch.setattr(ext_tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        ext_tools.ctypes.util, "find_library", lambda _name: library_name
    )
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LIBRARY_PATH", raising=False)
    monkeypatch.setenv(search_variable, str(tmp_path))
    monkeypatch.setattr(ext_tools.shutil, "which", lambda _name: None)

    assert ext_tools.get_library_path("omp") == str(library)


def test_get_library_path_uses_ldconfig_from_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library_name = "libomp.so.5"
    library = "/usr/lib/x86_64-linux-gnu/libomp.so.5"

    monkeypatch.setattr(ext_tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        ext_tools.ctypes.util, "find_library", lambda _name: library_name
    )
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LIBRARY_PATH", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/sbin")
    monkeypatch.setattr(ext_tools.shutil, "which", lambda _name: "/sbin/ldconfig")
    monkeypatch.setattr(
        ext_tools.subprocess,
        "run",
        lambda *_args, **_kwargs: CompletedProcess(
            args=["/sbin/ldconfig", "-p"],
            returncode=0,
            stdout=f"\t{library_name} (libc6,x86-64) => {library}\n",
        ),
    )

    assert ext_tools.get_library_path("omp") == library


def test_get_library_path_falls_back_to_sbin_ldconfig_when_not_on_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library_name = "libomp.so.5"
    library = "/usr/lib/x86_64-linux-gnu/libomp.so.5"

    monkeypatch.setattr(ext_tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        ext_tools.ctypes.util, "find_library", lambda _name: library_name
    )
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LIBRARY_PATH", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(ext_tools.shutil, "which", lambda _name: None)

    original_is_file = ext_tools.Path.is_file

    def is_file(path: Path) -> bool:
        if path == Path("/sbin/ldconfig"):
            return True
        return original_is_file(path)

    monkeypatch.setattr(ext_tools.Path, "is_file", is_file)
    monkeypatch.setattr(
        ext_tools.subprocess,
        "run",
        lambda *_args, **_kwargs: CompletedProcess(
            args=["/sbin/ldconfig", "-p"],
            returncode=0,
            stdout=f"\t{library_name} (libc6,x86-64) => {library}\n",
        ),
    )

    assert ext_tools.get_library_path("omp") == library
