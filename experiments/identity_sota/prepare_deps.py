"""Extract already downloaded, compatible wheels into the isolated deps folder.

No pip installation or changes to the deployment's Python environment occur.
Use the requirements files to acquire Python 3.10/aarch64 wheels first.
"""
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent


def main():
    target=(ROOT/'deps').resolve()
    target.mkdir(exist_ok=True)
    wheels=sorted((ROOT/'cache/wheels').glob('*.whl'))
    if not wheels:raise FileNotFoundError('No prepared wheels in cache/wheels')
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            for member in archive.infolist():
                if not (target/member.filename).resolve().is_relative_to(target):
                    raise ValueError(f'Unsafe archive member in {wheel.name}')
            archive.extractall(target)
        print(wheel.name)
    # Official KPR scheduler dependency is provided as source, not a PyPI wheel.
    import shutil
    scheduler=ROOT/'cache/cosine_annealing_warmup'
    if scheduler.exists():shutil.copytree(scheduler,target/scheduler.name,dirs_exist_ok=True)


if __name__=='__main__':main()
