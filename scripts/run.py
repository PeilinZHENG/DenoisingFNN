"""Launch repository tasks with the current Python interpreter."""

import argparse
import os
from pathlib import Path
import runpy
import sys


MODULES = {
    "probe": "denoisingfnn.probe",
    "probe-auxiliary": "denoisingfnn.probe.auxiliary_pilot",
    "probe-drift": "denoisingfnn.probe.drift",
    "probe-drift-auxiliary": "denoisingfnn.probe.drift_auxiliary",
    "train": "denoisingfnn.legacy.train",
    "train-rtd": "denoisingfnn.legacy.train_rtd",
    "generate-1d": "denoisingfnn.legacy.datagen1D",
    "generate-2d": "denoisingfnn.legacy.datagen2D",
    "evaluate": "denoisingfnn.legacy.test",
    "visualize": "denoisingfnn.legacy.vis",
    "reconstruct": "denoisingfnn.legacy.reconstruction",
    "migrate-dataset": "denoisingfnn.legacy.dataset_migration",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=MODULES)
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments passed to the task")
    args = parser.parse_args()
    module = MODULES[args.command]

    probe_command = args.command.startswith("probe")
    if not probe_command and args.command not in ("train", "train-rtd") and args.arguments:
        message = f"{args.command} uses settings in {module.replace('.', '/')}.py."
        if args.arguments in (["-h"], ["--help"]):
            print(message)
            return
        parser.error(message)

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    if not probe_command:
        os.chdir(repo_root)
    sys.argv[1:] = args.arguments
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
