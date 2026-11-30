import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient


def execute_notebook(notebook_path: Path, kernel_name: str) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(
        notebook,
        timeout=1200,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()
    nbformat.write(notebook, notebook_path)
    print(f"Выполнен {notebook_path.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Воспроизведение лабораторных 1–5 и общего сравнения")
    parser.add_argument(
        "--compare-only", action="store_true",
        help="Пересчитать сравнение по сохранённым предсказаниям без повторного обучения",
    )
    arguments = parser.parse_args()
    project_directory = Path(__file__).resolve().parent
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"]:
        os.environ[variable] = "2"
    with tempfile.TemporaryDirectory(prefix="ai-frameworks-jupyter-") as temporary_directory:
        runtime_directory = Path(temporary_directory)
        for variable in ["JUPYTER_RUNTIME_DIR", "IPYTHONDIR", "MPLCONFIGDIR"]:
            directory = runtime_directory / variable.lower()
            directory.mkdir()
            os.environ[variable] = str(directory)
        kernel_name = "ai-frameworks-python"
        kernel_directory = runtime_directory / "jupyter" / "kernels" / kernel_name
        kernel_directory.mkdir(parents=True)
        kernel_specification = {
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "AI Frameworks project Python", "language": "python",
        }
        (kernel_directory / "kernel.json").write_text(json.dumps(kernel_specification), encoding="utf-8")
        os.environ["JUPYTER_PATH"] = str(runtime_directory / "jupyter")
        if not arguments.compare_only:
            for number in range(1, 6):
                path = project_directory / f"lab{number}" / f"lab{number}.ipynb"
                execute_notebook(path, kernel_name)
        execute_notebook(project_directory / "results_comparison.ipynb", kernel_name)


if __name__ == "__main__":
    main()
