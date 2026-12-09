#!/usr/bin/env python3
"""Parse CLUSTER STAGE lines of a coordinator (C) or worker (W0) log into per-attempt dicts."""
import re, sys, statistics as st, collections, json
RX = re.compile(r'^CLUSTER STAGE (C|W\d+) ([0-9a-f]{32}) (\S+) t=([0-9.]+) unix_ms=(\d+)(.*)$')
def parse(path, role='C'):
    att = collections.OrderedDict()
    cur = None
    with open(path, errors='replace') as f:
        for line in f:
            m = RX.match(line)
            if m:
                r, aid, stage, t, ums, extra = m.groups()
                if not r.startswith(role[0]): continue
                a = att.setdefault(aid, {'id': aid, 's': {}, 'u': {}, 'x': {}, 'lines': []})
                if stage not in a['s']:
                    a['s'][stage] = float(t); a['u'][stage] = int(ums); a['x'][stage] = extra.strip()
                else:
                    a['s'].setdefault(stage + '#last', float(t)); a['s'][stage + '#last'] = float(t)
                cur = a
            elif cur is not None:
                if line.startswith('BLOCK CLUSTER CUT:'):
                    mm = re.search(r'windows (\d+) · cycles (\d+).*cut \[(\d+)\].*modelled time a machine \[(\d+), (\d+)\].*pass ([0-9.]+)s', line)
                    if mm:
                        cur['windows'] = int(mm.group(1)); cur['cycles'] = int(mm.group(2)); cur['cut'] = int(mm.group(3))
                        cur['model'] = (int(mm.group(4)), int(mm.group(5))); cur['pass'] = float(mm.group(6))
                    mm = re.search(r'keccak256 (\d+) · ecrec (\d+)', line)
                    if mm: cur['keccak256'] = int(mm.group(1)); cur['ecrec'] = int(mm.group(2))
                elif line.startswith('BLOCK SERIES') and 'levels' not in cur and 'PUBLISHED' in cur['s']:
                    mm = re.search(r'levels ([0-9.]+)s · wall ([0-9.]+)s.*cycles (\d+) · (\w+)', line)
                    if mm:
                        cur['levels'] = float(mm.group(1)); cur['wall'] = float(mm.group(2)); cur['cycles_series'] = int(mm.group(3)); cur['mode'] = mm.group(4)
                    mm = re.search(r'block-(\d+)-', line)
                    if mm: cur['block'] = int(mm.group(1))
                elif line.startswith('BLOCK CLUSTER RANGE') or line.startswith('BLOCK OWNER COMMITS') or line.startswith('BLOCK KECCAK_RND STREAMED') or line.startswith('BLOCK CUT PADDING') or line.startswith('BLOCK WALKERS'):
                    cur['lines'].append(line.rstrip()[:1500])
    return att
if __name__ == '__main__':
    a = parse(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'C')
    print(len(a))
