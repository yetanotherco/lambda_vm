# Shared loader: per-pc rows with inline chain (innermost first) + real enclosing function from nm.
import bisect, re, collections
def short(path):
    path = re.sub(r'/root/zf/guestopt/v/\w+/ethrex/crates/guest-program-v2/crates/', 'gp2/', path)
    path = path.replace('/root/zf/guestopt/lambda/', 'lvm/')
    path = re.sub(r'/root/zf/guestopt/v/\w+/guest/', 'guest/', path)
    path = re.sub(r'.*/rustlib/src/rust/library/', 'rust/', path)
    path = re.sub(r'/root/.cargo/(registry/src/[^/]+|git/checkouts/[^/]+/[^/]+)/', 'dep/', path)
    return path
def fn(name):
    name = re.sub(r'::<.*', '', name); name = re.sub(r'^<(.*)>$', r'\1', name)
    name = re.sub(r'<(.*?)>', r'\1', name)
    return name.strip()
def load(sym, nm):
    addrs = []; names = []
    for l in open(nm):
        a, t, name = l.rstrip('\n').split(' ', 2)
        addrs.append(int(a, 16)); names.append(fn(name))
    rows = []
    for l in open(sym):
        pc, n, chain = l.rstrip('\n').split('\t'); n = int(n)
        frames = []
        for fr in chain.split('|'):
            name, _, loc = fr.partition('@')
            frames.append((fn(name), short(loc.rsplit(':', 1)[0])))
        i = bisect.bisect_right(addrs, int(pc, 16)) - 1
        real = names[i] if i >= 0 else '?'
        # replace the outermost frame's name (a local label under line-tables-only) by the real symbol
        frames[-1] = (real, frames[-1][1])
        rows.append((int(pc, 16), n, frames, real))
    return rows
