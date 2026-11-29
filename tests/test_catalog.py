import subprocess
import sys

from intent_bench.catalog import catalog


def test_every_original_registration_has_a_destination():
    from collections import Counter
    rows=catalog()
    assert len({r['name'] for r in rows})==309
    assert Counter(r['provider'] for r in rows)=={'triton':54,'cutile':37,'mojo':199,'weft':6,'bangc':13}


def test_discovery_does_not_import_optional_sdks():
    script="""
import ast, pathlib, sys
import compilerinfra_bench
import intent_bench
from intent_bench.cli import main
main(['list', '--json'])
assert not set(('intent','intentdsl','torch','triton','cuda')) & sys.modules.keys()

# Skeleton package must have zero product imports; suite must not import compiler internals.
skeleton_root = pathlib.Path(compilerinfra_bench.__file__).resolve().parent
for path in skeleton_root.rglob('*.py'):
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        else:
            continue
        for mod in mods:
            assert not mod.startswith(('intent', 'intentdsl', 'intent_bench')), f'{path}: forbidden {mod}'

forbidden_prefixes = (
    'intentdsl.levels', 'intentdsl.exits', 'intentdsl.runtime', 'intentdsl.compiler',
    'intent.compiler', 'intent.ir', 'intent.passes', 'intent.backends',
)
suite_root = pathlib.Path(intent_bench.__file__).resolve().parent
for path in suite_root.rglob('*.py'):
    if 'corpus' in path.parts:
        continue
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        else:
            continue
        for mod in mods:
            assert not mod.startswith(forbidden_prefixes), f'{path}: forbidden private import {mod}'
"""
    subprocess.run([sys.executable,'-c',script],check=True,capture_output=True,text=True)
