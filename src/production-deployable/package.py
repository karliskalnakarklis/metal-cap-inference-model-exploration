"""Make the bundle in src/bundle/: the folder copied as it is to D:\\IMDprograms\\Neuron\\PatchCore\\ on the line PC.

  python\\                        Python (the Windows embeddable package from python.org) + numpy, onnxruntime (CPU),
                                 onnx, Pillow; runs from its folder, nothing is installed
  build_model.py, settings.json  copied from this folder
  features.onnx, template.onnx   exported by export_models.py
Needs internet once (python.org and PyPI; the Python download is kept in .cache\\). Ends by starting the bundle's own
Python with an almost empty PATH, to show it needs nothing installed (apart from the VC++ runtime, see
PRODUCTION-DEPLOYABLE.md).
Run:  python src/production-deployable/package.py
"""
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / 'bundle'
CACHE = HERE / '.cache'
PYTHON_VERSION = '3.12.10'   # same as the repo's .venv
PYTHON_ZIP = f'python-{PYTHON_VERSION}-embed-amd64.zip'
# versions as in .venv; installed without their own dependencies, so only what build_model.py needs is listed
# (onnxruntime's sympy and coloredlogs are only for its developer tools: 80 MB less)
PACKAGES = ['numpy==2.5.2', 'onnxruntime==1.22.0', 'onnx==1.23.2', 'pillow==12.3.0',
            'protobuf==7.36.2', 'ml_dtypes==0.6.0', 'typing_extensions==4.16.0', 'flatbuffers==25.12.19',
            'packaging==26.3']
COPIED = ['build_model.py', 'settings.json']


def python_zip():
    path = CACHE / PYTHON_ZIP
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        url = f'https://www.python.org/ftp/python/{PYTHON_VERSION}/{PYTHON_ZIP}'
        print(f'download:  {url}')
        urllib.request.urlretrieve(url, path)
    return path


def add_python(folder):
    """The embeddable Python in `folder`, with the packages in folder\\Lib\\site-packages."""
    with zipfile.ZipFile(python_zip()) as z:
        z.extractall(folder)
    pth = next(folder.glob('python*._pth'))   # the embeddable Python's search path: add site-packages
    lines = pth.read_text(encoding='utf-8').splitlines()
    lines.insert(lines.index('.') + 1, 'Lib\\site-packages')
    pth.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check',
                    '--target', str(folder / 'Lib' / 'site-packages'), '--only-binary=:all:', '--platform', 'win_amd64',
                    '--python-version', PYTHON_VERSION.rsplit('.', 1)[0], '--implementation', 'cp', '--no-deps',
                    *PACKAGES],
                   check=True)
    print(f'python:    {PYTHON_VERSION} + {", ".join(PACKAGES[:4])} (+ what they need)')


def smoke_test():
    """The bundle's Python, started with only Windows' own folders on the PATH, imports everything."""
    system = os.environ['SystemRoot']
    env = {'SystemRoot': system, 'PATH': f'{system}\\System32;{system}'}
    result = subprocess.run([str(BUNDLE / 'python' / 'python.exe'), str(BUNDLE / 'build_model.py'), '--help'],
                            env=env, cwd=str(BUNDLE), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'the bundle does not start:\n{result.stdout}{result.stderr}')
    print('check:     the bundle starts with its own Python')


def main():
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir(parents=True)
    add_python(BUNDLE / 'python')
    import export_models   # needs PyTorch: imported only here
    export_models.export(BUNDLE)
    for name in COPIED:
        shutil.copy(HERE / name, BUNDLE / name)
    smoke_test()
    size = sum(f.stat().st_size for f in BUNDLE.rglob('*') if f.is_file())
    print(f'bundle:    {BUNDLE} ({size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
