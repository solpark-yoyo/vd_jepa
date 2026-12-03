"""공식 VideoPhy / VideoPhy-2 inference script 를 고치지 않고 transformers 4.57 에서 돌리는 runner.

문제: 공식 script 는 `mplug_owl_video` 를 최상위 package 로 import 한다. transformers 4.57 은 config 를 log 로 찍을 때
기본값 config 를 새로 만들고, 그때 configuration_mplug_owl.py 의 `from ..llama.configuration_llama import LlamaConfig`
(원래 transformers.models 안에 있던 code 의 상대 import) 가 "beyond top-level package" 로 깨진다.
해결: 가짜 부모 package `_vphy` 를 만들어 `_vphy.llama` = transformers.models.llama 로 두고, mplug_owl_video 를
`_vphy.mplug_owl_video` 로 올린 뒤 `mplug_owl_video[.*]` 이름으로도 alias 한다. 그 다음 공식 script 를 __main__ 으로 실행.

  python utils_local/physbench/vp_runner.py <공식 script 경로> [그 script 의 인자 …]   (cwd = 공식 script 폴더)
"""
import importlib
import importlib.util
import os
import pkgutil
import runpy
import sys
import types


def install(pkg_dir):
    parent = types.ModuleType("_vphy"); parent.__path__ = []
    sys.modules["_vphy"] = parent
    sys.modules["_vphy.llama"] = importlib.import_module("transformers.models.llama")
    sys.modules["_vphy.llama.configuration_llama"] = importlib.import_module("transformers.models.llama.configuration_llama")
    spec = importlib.util.spec_from_file_location("_vphy.mplug_owl_video", os.path.join(pkg_dir, "__init__.py"),
                                                  submodule_search_locations=[pkg_dir])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["_vphy.mplug_owl_video"] = pkg
    sys.modules["mplug_owl_video"] = pkg
    spec.loader.exec_module(pkg)
    for m in pkgutil.iter_modules([pkg_dir]):
        mod = importlib.import_module(f"_vphy.mplug_owl_video.{m.name}")
        sys.modules[f"mplug_owl_video.{m.name}"] = mod
    # transformers 4.57: _keep_in_fp32_modules 의 이름이 실제 module 에 없으면 post_init 에서 ValueError.
    # 옛 transformers 에서는 없는 이름은 그냥 무시됐다 (mPLUG-Owl 에는 "wo" 가 없음) → 같은 동작이 되게 실제로 있는 이름만 남김.
    from transformers import PreTrainedModel
    mm = sys.modules["mplug_owl_video.modeling_mplug_owl"]
    orig = PreTrainedModel.post_init

    def post_init(self):
        keep = getattr(self, "_keep_in_fp32_modules", None)
        if keep:
            names = {n.split(".")[-1] for n, _ in self.named_modules()}
            self._keep_in_fp32_modules = [k for k in keep if k in names]
        return orig(self)

    for v in vars(mm).values():
        if isinstance(v, type) and issubclass(v, PreTrainedModel):
            v.post_init = post_init


def main():
    script = os.path.abspath(sys.argv[1])
    sdir = os.path.dirname(script)
    sys.path.insert(0, sdir)
    install(os.path.join(sdir, "mplug_owl_video"))
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
