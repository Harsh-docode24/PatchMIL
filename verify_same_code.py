"""Prove that the commented edition is the same program as the code that produced the paper's results.

The folder ``as_run/`` holds byte-identical copies of the files that produced every reported fit.  The folder
``commented/`` holds the same files with research-level comments and docstrings.  Comments and docstrings do not
change what Python executes, but a slip while editing could.  This script therefore compares the two editions
mechanically:

1. Each file of ``commented/`` is parsed into its abstract syntax tree (AST), and so is its counterpart in
   ``as_run/``.  Comments and line breaks are not part of an AST.  Docstrings are removed from both trees.  The two
   trees must then be exactly equal: every statement, name, number, string and default value, in the same order.
2. The SHA-256 of the as-run model, training and data modules is compared with the fingerprint that each of the 180
   fits stored when it was trained (``FIT_FINGERPRINTS`` below, copied from the fits' ``complete.json``).

Run:  python verify_same_code.py          (standard library only; exits with status 1 if anything differs)
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AS_RUN, COMMENTED = HERE / 'as_run', HERE / 'commented'

# SHA-256 stored by the fits in runs/<dataset>/<condition>/<fold>_seed<k>/complete.json ("fingerprint")
FIT_FINGERPRINTS = {
    'revision_v5_architecture/src/patchmil_v5.py': 'c056c708536e31e65e9d18ada06fe436139311801bce469ed4342c2ffcb79d0a',
    'revision_v5_architecture/src/train_v5.py': '65af67bf6eac9b1cb9eed0b71578562a05a59ea9e827b6fb00df9485e65168ed',
    'revision_v5_architecture/src/data_mmn.py': '16731fbce660141fdb72f6dbe6f3de908928e3cda4d0d783ccc4484d7a788cae',
    'revision_v5_architecture/src/data_jin.py': '345d6b1228778a89a83a6b013fe44b003eed2ec94ca5095fb091bb6417f279a7',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_only(path):
    """The file's AST as text, without docstrings.  Comments and layout never enter an AST."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def main():
    ok = True
    files = sorted(COMMENTED.rglob('*.py'))
    print(f'{len(files)} Python files in commented/\n')
    for path in files:
        rel = path.relative_to(COMMENTED)
        original = AS_RUN / rel
        if not original.exists():
            print(f'NO COUNTERPART  {rel}')
            ok = False
            continue
        if sha256(path) == sha256(original):
            verdict = 'identical file (not re-commented)'
        elif code_only(path) == code_only(original):
            verdict = 'IDENTICAL CODE (comments and docstrings differ)'
        else:
            verdict = 'DIFFERENT CODE  <-- must not happen'
            ok = False
        print(f'{verdict:50s} {rel}')
    print('\nas-run files against the fingerprints stored by the 180 fits:')
    for rel, want in FIT_FINGERPRINTS.items():
        same = sha256(AS_RUN / rel) == want
        ok = ok and same
        print(f'  {"equal" if same else "DIFFERENT"}  {rel}')
    print('\nRESULT:', 'the commented edition is the same program as the as-run code' if ok else 'CHECK FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
