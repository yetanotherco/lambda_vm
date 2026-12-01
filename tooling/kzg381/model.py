# Reference model of the purpose-written KZG verify (call-level algorithm), pure Python.
# Run from the repository root over the consensus specs' vectors:
#   python3 tooling/kzg381/model.py crypto/ethrex-crypto/testdata/kzg/verify_kzg_proof.txt
import gzip, sys
p = 0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab
r = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001
XABS = 0xd201000000010000   # |x|, x negative
CALLS = {'fp':0,'fp2':0}
# ---- Fp ----
def fmul(a,b): CALLS['fp']+=1; return a*b%p
def fadd(a,b): CALLS['fp']+=1; return (a+b)%p
def fsub(a,b): CALLS['fp']+=1; return (a-b)%p
def fpow(a,e):
    # 4-bit fixed window
    tab=[1,a]
    for i in range(2,16): tab.append(fmul(tab[-1],a))
    nib=[]
    while e: nib.append(e&15); e>>=4
    acc=tab[nib[-1]]
    for d in reversed(nib[:-1]):
        for _ in range(4): acc=fmul(acc,acc)
        if d: acc=fmul(acc,tab[d])
    return acc
def finv(a): return fpow(a,p-2)
# ---- Fp2 = Fp[u]/(u^2+1) ----
def mul2(a,b): CALLS['fp2']+=1; return ((a[0]*b[0]-a[1]*b[1])%p,(a[0]*b[1]+a[1]*b[0])%p)
def add2(a,b): CALLS['fp2']+=1; return ((a[0]+b[0])%p,(a[1]+b[1])%p)
def sub2(a,b): CALLS['fp2']+=1; return ((a[0]-b[0])%p,(a[1]-b[1])%p)
XI=(1,1); Z2=(0,0); O2=(1,0)
def inv2_raw(a):   # host-side only (table generation)
    n=pow(a[0]*a[0]+a[1]*a[1],p-2,p); return (a[0]*n%p,(-a[1])*n%p)
# ---- Fp12 as 6 Fp2 coefficients over w, w^6 = XI ----
ONE12=[O2,Z2,Z2,Z2,Z2,Z2]
def mul12(a,b):
    lo=[None]*6; hi=[None]*5
    for i in range(6):
        for j in range(6):
            t=mul2(a[i],b[j]); k=i+j
            if k<6: lo[k]=t if lo[k] is None else add2(lo[k],t)
            else: hi[k-6]=t if hi[k-6] is None else add2(hi[k-6],t)
    return [add2(lo[k],mul2(hi[k],XI)) if k<5 else lo[k] for k in range(6)]
def sqr12(a):
    m=lambda i,j: mul2(a[i],a[j])
    dbl=lambda t: add2(t,t)
    c0=add2(m(0,0),mul2(add2(dbl(add2(m(1,5),m(2,4))),m(3,3)),XI))
    c1=dbl(add2(m(0,1),mul2(add2(m(2,5),m(3,4)),XI)))
    c2=add2(add2(dbl(add2(m(0,2),mul2(m(3,5),XI))),m(1,1)),mul2(m(4,4),XI))
    c3=dbl(add2(add2(m(0,3),m(1,2)),mul2(m(4,5),XI)))
    c4=add2(add2(dbl(add2(m(0,4),m(1,3))),m(2,2)),mul2(m(5,5),XI))
    c5=dbl(add2(add2(m(0,5),m(1,4)),m(2,3)))
    return [c0,c1,c2,c3,c4,c5]
def mul_line(f,a,b,c):
    # f * (a + b w^2 + c w^3), c an Fp2 with zero imaginary part
    xb=mul2(b,XI); xc=mul2(c,XI)
    o0=add2(add2(mul2(f[0],a),mul2(f[4],xb)),mul2(f[3],xc))
    o1=add2(add2(mul2(f[1],a),mul2(f[5],xb)),mul2(f[4],xc))
    o2=add2(add2(mul2(f[2],a),mul2(f[0],b)),mul2(f[5],xc))
    o3=add2(add2(mul2(f[3],a),mul2(f[1],b)),mul2(f[0],c))
    o4=add2(add2(mul2(f[4],a),mul2(f[2],b)),mul2(f[1],c))
    o5=add2(add2(mul2(f[5],a),mul2(f[3],b)),mul2(f[2],c))
    return [o0,o1,o2,o3,o4,o5]
def conj12(f):  # f^(p^6): w -> -w
    return [f[0],sub2(Z2,f[1]),f[2],sub2(Z2,f[3]),f[4],sub2(Z2,f[5])]
def pow2_raw(a,e):
    res=O2
    while e:
        if e&1: res=((res[0]*a[0]-res[1]*a[1])%p,(res[0]*a[1]+res[1]*a[0])%p)
        a=((a[0]*a[0]-a[1]*a[1])%p,(2*a[0]*a[1])%p); e>>=1
    return res
G1C=[pow2_raw(XI,i*(p-1)//6) for i in range(6)]       # frobenius: conj(f_i) * G1C[i]
G2C=[pow2_raw(XI,i*(p*p-1)//6) for i in range(6)]     # frobenius^2: f_i * G2C[i] (in Fp)
assert all(c[1]==0 for c in G2C)
def conj2(a): CALLS['fp']+=1; return (a[0],(-a[1])%p)
def frob12(f): return [conj2(f[0])]+[mul2(conj2(f[i]),G1C[i]) for i in range(1,6)]
def frob2_12(f): return [f[0]]+[mul2(f[i],G2C[i]) for i in range(1,6)]
# Fp6 = Fp2[v]/(v^3 - XI) helpers for the one Fp12 inversion (v = w^2)
def mul6(a,b):
    c0=add2(mul2(a[0],b[0]),mul2(add2(mul2(a[1],b[2]),mul2(a[2],b[1])),XI))
    c1=add2(add2(mul2(a[0],b[1]),mul2(a[1],b[0])),mul2(mul2(a[2],b[2]),XI))
    c2=add2(add2(mul2(a[0],b[2]),mul2(a[1],b[1])),mul2(a[2],b[0]))
    return [c0,c1,c2]
def inv2(a):
    n=fadd(fmul(a[0],a[0]),fmul(a[1],a[1])); ni=finv(n)
    return (fmul(a[0],ni),fsub(0,fmul(a[1],ni)))
def inv6(a):
    t0=sub2(mul2(a[0],a[0]),mul2(mul2(a[1],a[2]),XI))
    t1=sub2(mul2(mul2(a[2],a[2]),XI),mul2(a[0],a[1]))
    t2=sub2(mul2(a[1],a[1]),mul2(a[0],a[2]))
    d=add2(mul2(a[0],t0),mul2(add2(mul2(a[2],t1),mul2(a[1],t2)),XI))
    di=inv2(d)
    return [mul2(t0,di),mul2(t1,di),mul2(t2,di)]
def inv12(f):
    A=[f[0],f[2],f[4]]; B=[f[1],f[3],f[5]]
    A2=mul6(A,A); B2=mul6(B,B)
    vB2=[mul2(B2[2],XI),B2[0],B2[1]]
    D=[sub2(A2[i],vB2[i]) for i in range(3)]
    Di=inv6(D)
    a=mul6(A,Di); b=mul6(B,Di)
    return [a[0],sub2(Z2,b[0]),a[1],sub2(Z2,b[1]),a[2],sub2(Z2,b[2])]
THREE=(3,0); SIX=(6,0); SIXXI=(6,6)
def cyc_sqr(f):
    out=[None]*6
    # pairs (a,b) = (f0,f3), (f1,f4), (f2,f5)
    def pair(a,b):
        t=add2(mul2(a,a),mul2(mul2(b,b),XI)); return t,mul2(a,b)
    tA,uA=pair(f[0],f[3]); tB,uB=pair(f[1],f[4]); tC,uC=pair(f[2],f[5])
    dbl=lambda t: add2(t,t)
    out[0]=sub2(mul2(tA,THREE),dbl(f[0]))
    out[3]=add2(mul2(uA,SIX),dbl(f[3]))
    out[1]=add2(mul2(uC,SIXXI),dbl(f[1]))
    out[4]=sub2(mul2(tC,THREE),dbl(f[4]))
    out[2]=sub2(mul2(tB,THREE),dbl(f[2]))
    out[5]=add2(mul2(uB,SIX),dbl(f[5]))
    return out
def exp_x(m):   # m^x for the (negative) curve parameter, m in the cyclotomic subgroup
    acc=m
    for i in range(62,-1,-1):
        acc=cyc_sqr(acc)
        if (XABS>>i)&1: acc=mul12(acc,m)
    return conj12(acc)
def final_exp_is_one(f):
    m=mul12(conj12(f),inv12(f))            # ^(p^6-1)
    m=mul12(frob2_12(m),m)                 # ^(p^2+1)
    t0=mul12(exp_x(m),conj12(m))           # m^(x-1)
    t1=mul12(exp_x(t0),conj12(t0))         # m^((x-1)^2)
    t2=mul12(exp_x(t1),frob12(t1))         # ^(x+p)
    t3=mul12(mul12(exp_x(exp_x(t2)),frob2_12(t2)),conj12(t2))  # ^(x^2+p^2-1)
    res=mul12(t3,mul12(cyc_sqr(m),m))      # * m^3
    return res==ONE12
assert 3*(p**4-p**2+1)//r == (-XABS-1)**2*(-XABS+p)*(XABS**2+p*p-1)+3 and (p**4-p**2+1)%r==0
# ---- G1, Jacobian (X,Y,Z), infinity Z=0 ----
INF=(1,1,0)
def jdbl(P):
    X,Y,Z=P
    if Z==0: return INF
    A=fmul(X,X); B=fmul(Y,Y); C=fmul(B,B)
    XB=fmul(X,B); D=fmul(XB,4); E=fmul(A,3); F=fmul(E,E)
    X3=fsub(F,fadd(D,D))
    Y3=fsub(fmul(E,fsub(D,X3)),fmul(C,8))
    YZ=fmul(Y,Z); Z3=fadd(YZ,YZ)
    return (X3,Y3,Z3)
def jadd_affine(P,Q):   # Q = (x,y) affine, not infinity
    X,Y,Z=P
    if Z==0: return (Q[0],Q[1],1)
    ZZ=fmul(Z,Z); U2=fmul(Q[0],ZZ); S2=fmul(fmul(Q[1],Z),ZZ)
    H=fsub(U2,X); R=fsub(S2,Y)
    if H==0:
        return jdbl(P) if R==0 else INF
    HH=fmul(H,H); HHH=fmul(H,HH); V=fmul(X,HH)
    X3=fsub(fsub(fmul(R,R),HHH),fadd(V,V))
    Y3=fsub(fmul(R,fsub(V,X3)),fmul(Y,HHH))
    Z3=fmul(Z,H)
    return (X3,Y3,Z3)
def jmul_abs_x(P):   # [|x|] of affine P (64-bit, top bit set)
    acc=(P[0],P[1],1)
    for i in range(62,-1,-1):
        acc=jdbl(acc)
        if (XABS>>i)&1: acc=jadd_affine(acc,P)
    return acc
def jadd(P,Q):  # general Jacobian add (used once per subgroup check for [x]([x]P) base change avoided: see below)
    raise NotImplementedError
BETA=793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620350
def to_affine_raw(P):
    X,Y,Z=P; zi=pow(Z,p-2,p); return (X*zi*zi%p, Y*zi*zi*zi%p)
def jmul_abs_x_j(Pj):  # [|x|] of a Jacobian point: general add needed -> use affine via one inversion
    zi=finv(Pj[2]); zi2=fmul(zi,zi)
    A=(fmul(Pj[0],zi2),fmul(Pj[1],fmul(zi2,zi)))
    return jmul_abs_x(A)
def in_g1(P):  # P affine on the curve: phi(P) == -[x^2]P
    Q=jmul_abs_x(P)
    if Q[2]==0: return False
    Q=jmul_abs_x_j(Q)
    X,Y,Z=Q
    if Z==0: return False
    ZZ=fmul(Z,Z)
    return X==fmul(fmul(BETA,P[0]),ZZ) and Y==fmul(fsub(0,P[1]),fmul(ZZ,Z))
G1=(0x17f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb,
    0x08b3f481e3aaa0f1a09e30ed741d8ae4fcf5e095d5d00af600db18cb2c04b3edd03cc744a2888ae40caa232946c5e7e1)
NEG_G1=(G1[0],p-G1[1])
SQRT_E=(p+1)//4
def decompress(b):
    """48 bytes -> ('inf',) | ('pt',(x,y)) | None"""
    if not b[0]&0x80: return None
    if b[0]&0x40:
        return ('inf',) if b[0]==0xc0 and not any(b[1:]) else None
    sort=bool(b[0]&0x20)
    x=int.from_bytes(bytes([b[0]&0x1f])+b[1:],'big')
    if x>=p: return None
    rhs=fadd(fmul(fmul(x,x),x),4)
    y=fpow(rhs,SQRT_E)
    if fmul(y,y)!=rhs: return None
    if (y>(p-1)//2)!=sort: y=fsub(0,y)
    P=(x,y)
    return ('pt',P) if in_g1(P) else None
# ---- fixed G2 points: lines (A,B) per step, affine twist arithmetic done on the host ----
def lines_of(Q):
    def m(a,b): return ((a[0]*b[0]-a[1]*b[1])%p,(a[0]*b[1]+a[1]*b[0])%p)
    def s(a,b): return ((a[0]-b[0])%p,(a[1]-b[1])%p)
    def a_(a,b): return ((a[0]+b[0])%p,(a[1]+b[1])%p)
    out=[]; T=Q
    def step(T,lam,X2):
        A=s(m(lam,T[0]),T[1]); B=((-lam[0])%p,(-lam[1])%p)
        x3=s(s(m(lam,lam),T[0]),X2); y3=s(m(lam,s(T[0],x3)),T[1])
        return (A,B),(x3,y3)
    for i in range(62,-1,-1):
        lam=m(m((3,0),m(T[0],T[0])),inv2_raw(a_(T[1],T[1])))
        l,T=step(T,lam,T[0]); out.append(l)
        if (XABS>>i)&1:
            lam=m(s(Q[1],T[1]),inv2_raw(s(Q[0],T[0])))
            l,T=step(T,lam,Q[0]); out.append(l)
    return out
G2=((0x024aa2b2f08f0a91260805272dc51051c6e47ad4fa403b02b4510b647ae3d1770bac0326a805bbefd48056c8c121bdb8,
     0x13e02b6052719f607dacd3a088274f65596bd0d09920b61ab5da61bbdc7f5049334cf11213945d57e5ac7d055d042b7e),
    (0x0ce5d527727d6e118cc9cdc6da2e351aadfd9baa8cbdd3a76d429a695160d12c923ac9cc3baca289e193548608b82801,
     0x0606c4a02ea734cc32acd2b02bc28b99cb3e287e85a763af267492ab572e99ab3f370d275cec1da1aaa9075ff05f79be))
NEG_G2=(G2[0],((-G2[1][0])%p,(-G2[1][1])%p))
TAU_G2=((0x185cbfee53492714734429b7b38608e23926c911cceceac9a36851477ba4c60b087041de621000edc98edada20c1def2,
         0x15bfd7dd8cdeb128843bc287230af38926187075cbfbefa81009a2ce615ac53d2914e5870cb452d2afaaab24f3499f72),
        (0x014353bdb96b626dd7d5ee8599d1fca2131569490e28de18e82451a496a9c9794ce26d105941f383ee689bfbbb832a99,
         0x1666c54b0a32529503432fcae0181b4bef79de09fc63671fda5ed1ba9bfa07899495346f3d7ac9cd23048ef30d0a154f))
L_NEG_G2=lines_of(NEG_G2); L_TAU=lines_of(TAU_G2)
assert len(L_NEG_G2)==68
def miller(P1j,pi):
    """P1j Jacobian (not infinity) against -G2, pi affine (not infinity) against tau*G2."""
    X,Y,Z=P1j
    ZZ=fmul(Z,Z); Z3=fmul(ZZ,Z); XZ=fmul(X,Z)
    c1=(Y,0); c2=(pi[1],0); z3=(Z3,0); xz=(XZ,0); px=(pi[0],0)
    f=None; k=0
    def both(f,k):
        A1,B1=L_NEG_G2[k]; A2,B2=L_TAU[k]
        a1=mul2(A1,z3); b1=mul2(B1,xz); b2=mul2(B2,px)
        if f is None:
            f=[a1,Z2,b1,c1,Z2,Z2]   # first line taken as f (f = 1 before)
        else:
            f=mul_line(f,a1,b1,c1)
        return mul_line(f,A2,b2,c2)
    for i in range(62,-1,-1):
        if f is not None: f=sqr12(f)
        f=both(f,k); k+=1
        if (XABS>>i)&1:
            f=both(f,k); k+=1
    return conj12(f)
def verify(commitment,z,y,proof):
    """the precompile's check after the versioned hash: True / False (failed) / None (refused input)"""
    zi=int.from_bytes(z,'big'); yi=int.from_bytes(y,'big')
    C=decompress(commitment)
    if C is None: return None
    if zi>=r or yi>=r: return None
    PI=decompress(proof)
    if PI is None: return None
    acc=INF
    for i in range(254,-1,-1):
        acc=jdbl(acc)
        if PI[0]=='pt' and (zi>>i)&1: acc=jadd_affine(acc,PI[1])
        if (yi>>i)&1: acc=jadd_affine(acc,NEG_G1)
    if C[0]=='pt': acc=jadd_affine(acc,C[1])
    if PI[0]=='inf': return acc[2]==0
    if acc[2]==0: return False
    return final_exp_is_one(miller(acc,PI[1]))
if __name__=='__main__':
    # sanity: subgroup test
    assert in_g1(G1) and not in_g1((0,2)) and not in_g1((0,p-2))
    path=sys.argv[1]
    ok=0; n=0; tot=[]
    for line in open(path):
        f=line.split()
        if not f or f[0].startswith('#') or len(f)!=6: continue
        name,c,z,y,pf,out=f
        n+=1
        want={'true':True,'false':False,'null':None}[out]
        try:
            cb=bytes.fromhex(c); zb=bytes.fromhex(z); yb=bytes.fromhex(y); pb=bytes.fromhex(pf)
            if len(cb)!=48 or len(zb)!=32 or len(yb)!=32 or len(pb)!=48: got=None
            else:
                CALLS['fp']=CALLS['fp2']=0
                got=verify(cb,zb,yb,pb)
                tot.append((CALLS['fp'],CALLS['fp2'],name))
        except ValueError: got=None
        if got==want: ok+=1
        else: print('MISMATCH',name,got,want)
    print(ok,'of',n,'agree')
    tot.sort(); print('min calls',tot[0],'max',tot[-1])
