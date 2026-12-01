"""Launch the optional Qwen3.5-4B text dialogue on Windows x64 CPU."""

import ctypes
import os
from pathlib import Path
import sys


def main() -> None:
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise SystemExit("此入口需要 Windows x64 和 64 位 Python。")

    project = Path(__file__).resolve().parents[1]
    model = project / "models" / "llm" / "Qwen3.5-4B-Q4_K_M.gguf"
    bindings = project / "outputs" / "llm-v038"
    native = project / "outputs" / "llama-b12651-cpu"
    for path in (model, bindings / "llama_cpp", native / "llama.dll", native / "ggml.dll"):
        if not path.exists():
            raise SystemExit(f"缺少 {path}。安装步骤见 dialogue/local_4b_setup.md。")
    if not model.is_file() or model.stat().st_size != 2_740_937_888:
        raise SystemExit(f"模型大小与发布文件不符，请核验 {model} 的 SHA-256。")

    os.environ["LLAMA_CPP_LIB_PATH"] = str(native)
    sys.path.insert(0, str(bindings))
    with os.add_dll_directory(str(native)):
        ggml = ctypes.CDLL(str(native / "ggml.dll"))
        load_backends = ggml.ggml_backend_load_all_from_path
        load_backends.argtypes = [ctypes.c_char_p]
        load_backends.restype = None
        load_backends(os.fsencode(native))

        import llama_cpp

        if llama_cpp.__version__ != "0.3.38" or not Path(llama_cpp.__file__).resolve().is_relative_to(bindings):
            raise SystemExit("请检查 outputs/llm-v038 中的 llama-cpp-python 0.3.38。")

        from dialogue.chat import main as chat

        sys.argv.extend(("--profile", "quality", "--model", str(model)))
        print("本机实验  Qwen3.5-4B Q4_K_M · Windows CPU", flush=True)
        chat()


if __name__ == "__main__":
    main()
