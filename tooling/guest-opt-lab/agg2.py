import sys, collections, re
f = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 80
def short(path):
    path = path.replace('/root/zf/guestopt/v/ctl/ethrex/crates/guest-program-v2/crates/', 'gp2/')
    path = re.sub(r'/root/zf/guestopt/v/\w+/ethrex/crates/guest-program-v2/crates/', 'gp2/', path)
    path = path.replace('/root/zf/guestopt/lambda/', 'lvm/')
    path = re.sub(r'/root/zf/guestopt/v/\w+/guest/', 'guest/', path)
    path = re.sub(r'.*/rustlib/src/rust/library/', 'rust/', path)
    path = re.sub(r'/root/.cargo/(registry/src/[^/]+|git/checkouts/[^/]+/[^/]+)/', 'dep/', path)
    return path
def fn(name):
    name = re.sub(r'::<.*', '', name)
    name = re.sub(r'^<(.*)>$', r'\1', name)
    name = re.sub(r'<(.*?)>', r'\1', name)
    return name
agg = collections.Counter(); tot = 0
for l in open(f):
    pc, n, chain = l.rstrip('\n').split('\t')
    n = int(n); tot += n
    frames = chain.split('|')
    key = None
    for fr in frames:
        name, _, loc = fr.partition('@')
        path = short(loc.rsplit(':', 1)[0])
        if path.startswith('rust/') and not path.startswith('rust/compiler-builtins'):
            continue
        key = path + '  ' + fn(name)
        break
    if key is None:
        name, _, loc = frames[-1].partition('@')
        key = short(loc.rsplit(':', 1)[0]) + '  ' + fn(name)
    agg[key] += n
print('total', tot)
for k, v in agg.most_common(top):
    print('%10d %5.2f%%  %s' % (v, 100.0 * v / tot, k[:170]))
