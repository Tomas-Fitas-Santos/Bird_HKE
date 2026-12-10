"""Prepare the official DCNv4 package for the HRVMamba pose configuration."""
from pathlib import Path
import sys


def prepare(package):
    replacements = {
        '__init__.py': (
            ('from .functions import DCNv4Function, FlashDeformAttnFunction',
             'from .functions import DCNv4Function'),
            ('from .modules import DCNv4, FlashDeformAttn', 'from .modules import DCNv4'),
        ),
        'functions/__init__.py': (
            ('from .flash_deform_attn_func import FlashDeformAttnFunction', ''),
        ),
        'modules/__init__.py': (
            ('from .flash_deform_attn import FlashDeformAttn', ''),
        ),
    }
    for relative, pairs in replacements.items():
        path = package / relative
        source = path.read_text(encoding='utf-8')
        for original, replacement in pairs:
            count = source.count(original)
            if count != 1:
                raise RuntimeError(f'Unexpected DCNv4 initializer at {path}: {original}')
            source = source.replace(original, replacement)
        path.write_text(source, encoding='utf-8')


def fix_backward_launch(package):
    path = package / 'functions/dcnv4_func.py'
    source = path.read_text(encoding='utf-8')
    begin = source.index('def find_spec_bwd(')
    end = source.index('class DCNv4Function', begin)
    function = source[begin:end]
    original = '    ms = factors(B*H*W)'
    if function.count(original) != 1:
        raise RuntimeError(f'Unexpected DCNv4 backward launch selector at {path}')
    replacement = (
        '    # One spatial point in HRVMamba can exceed CUDA\'s block limit.\n'
        '    # Use the same kernel with a supported wider per-thread vector.\n'
        '    if G * C // d_stride > 1024:\n'
        '        d_stride = next(width for width in (2, 4, 8)\n'
        '                        if C % width == 0 and G * C // width <= 256)\n'
        '    ms = factors(B*H*W)'
    )
    path.write_text(source[:begin] + function.replace(original, replacement) + source[end:],
                    encoding='utf-8')


if __name__ == '__main__':
    package = Path(sys.argv[1])
    prepare(package)
    fix_backward_launch(package)
