from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


def _load_bundled_runtime():
    name = "kandinsky_image_sr"
    if name in sys.modules:
        return
    package_dir = Path(__file__).parent / name
    spec = spec_from_file_location(
        name, package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the bundled Kandinsky ImageSR runtime")
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise


async def comfy_entrypoint():
    _load_bundled_runtime()
    from ._node import comfy_entrypoint as create_extension

    return await create_extension()
