#!/usr/bin/env python3
"""SASS-level equality of a PDL twin and the admitted kernel it replaces.

A source twin of an admitted cubin (e.g. cuda/mhc_split_v41.cu for aot/sources/mhc.cu) is
the same source plus MIRAGE_V41_PDL_ENTRY. This check proves, from the machine code both
toolchains produce, that the twin executes the admitted kernel's instructions: it dumps
both functions with cuobjdump -sass and requires that

  * B minus its PDL instructions (PREEXIT = griddepcontrol.launch_dependents, ACQBULK =
    griddepcontrol.wait) has as many instructions as A, trailing NOP padding excluded;
  * the first WINDOW instructions are the same multiset (ptxas may schedule the shared
    window / index setup around the PDL pair);
  * every later instruction is identical in order and operands, code addresses (branch,
    call, BSSY, return-address MOV targets) compared after mapping A's addresses to B's.

Operand-reuse cache hints (.reuse) are ignored: they do not change results. Exit 0 when
equal, 1 otherwise.

  sass_equiv.py [--cuobjdump PATH] [--window 16] A.cubin A_FUNCTION B.(cubin|o) B_FUNCTION

FUNCTION is a substring of the function name in cuobjdump's listing, e.g.
  sass_equiv.py out/native/resident-aot/cubins/mhc.cubin hc_split_sinkhorn_kernel__kernel \\
      CMakeFiles/.../mhc_split_v41.cu.o mhc_split_pdl
"""
import argparse
import re
import subprocess
import sys

PDL = {'PREEXIT', 'ACQBULK'}
CODE_ADDRESS_OPS = ('BRA', 'CALL', 'BSSY', 'BREAK', 'BRX', 'JMP')


def functions(cuobjdump, path):
    text = subprocess.run([cuobjdump, '-sass', path], check=True, capture_output=True, text=True).stdout
    out, name = {}, None
    for line in text.splitlines():
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            name = m.group(1)
            out[name] = []
            continue
        m = re.match(r'\s*/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;', line)
        if m and name is not None:
            out[name].append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).replace('.reuse', '')).strip()))
    return out


def pick(table, needle, path):
    names = [n for n in table if needle in n]
    if len(names) != 1:
        sys.exit('%s: %d functions match %r: %s' % (path, len(names), needle, names))
    code = table[names[0]]
    while code and code[-1][1] == 'NOP':
        code.pop()
    return names[0], code


def opcode(instruction):
    return re.sub(r'^@!?U?P[T0-9]+ ', '', instruction).split(' ')[0].split('.')[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--cuobjdump', default='cuobjdump')
    parser.add_argument('--window', type=int, default=16)
    parser.add_argument('a')
    parser.add_argument('a_function')
    parser.add_argument('b')
    parser.add_argument('b_function')
    args = parser.parse_args()
    a_name, a = pick(functions(args.cuobjdump, args.a), args.a_function, args.a)
    b_name, b = pick(functions(args.cuobjdump, args.b), args.b_function, args.b)
    pdl = [(hex(addr), ins) for addr, ins in b if opcode(ins) in PDL]
    if any(opcode(ins) in PDL for _, ins in a):
        sys.exit('A already contains PDL instructions')
    core = [(addr, ins) for addr, ins in b if opcode(ins) not in PDL]
    print('A %s: %d instructions; B %s: %d + PDL %s' % (a_name, len(a), b_name, len(core), pdl))
    if len(a) != len(core):
        print('NOT EQUAL: instruction counts differ')
        return 1
    address = {aa: ba for (aa, _), (ba, _) in zip(a, core)}

    def mapped(instruction):
        if opcode(instruction) in CODE_ADDRESS_OPS or re.match(r'^(@!?U?P[T0-9]+ )?MOV R\d+, 0x', instruction):
            return re.sub(r'0x([0-9a-f]+)', lambda m: hex(address.get(int(m.group(1), 16), int(m.group(1), 16))),
                          instruction)
        return instruction

    na, nb = [mapped(ins) for _, ins in a], [ins for _, ins in core]
    window = args.window
    if sorted(na[:window]) != sorted(nb[:window]):
        print('NOT EQUAL: the first %d instructions differ as a multiset' % window)
        for x, y in zip(na[:window], nb[:window]):
            print('  %-60s | %s' % (x, y))
        return 1
    rest = [(i, x, y) for i, (x, y) in enumerate(zip(na[window:], nb[window:]), window) if x != y]
    if rest:
        print('NOT EQUAL: %d of the %d instructions after the window differ' % (len(rest), len(na) - window))
        for i, x, y in rest[:20]:
            print('  %4d %-60s | %s' % (i, x, y))
        return 1
    float_ops = sum(1 for x in na if opcode(x) in ('FFMA', 'FADD', 'FMUL', 'FMNMX', 'MUFU', 'FSETP', 'FSEL', 'FCHK'))
    print('EQUAL: first %d instructions as a multiset, the other %d in order (%d floating-point instructions)'
          % (window, len(na) - window, float_ops))
    return 0


if __name__ == '__main__':
    sys.exit(main())
