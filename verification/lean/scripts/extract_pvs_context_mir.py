import re
from mir_common import checked, CALL
from extract_endgame_order_mir import code
from functools import cache
from mir_common import GOTO

def edges(term):
    if term in ('return;', 'unreachable;') or re.fullmatch(r'_\d+ = (?:(?:core::panicking::)?panic|(?:(?:std::rt|core::panicking)::)?panic_fmt)\(.+\) -> bb\d+;', term):
        return []
    if m := re.fullmatch(GOTO, term):
        return [int(m[1] or m[2])]
    if m := re.search(r' -> \[(?:return|success): bb(\d+), unwind: bb\d+\];$', term):
        return [int(m[1])]
    if term.startswith('switchInt('):
        return [int(v) for v in re.findall(r': bb(\d+)', term)]
    raise ValueError(term)


class Body:
    @cache
    def val(self, x):
        if m := re.fullmatch(r'(?:move |copy |&mut |&)?(.+)', x):
            x = m[1]
        if m := re.fullmatch(r'\(\*(_\d+)\)', x):
            return self.val(m[1])
        if re.fullmatch(r'_\d+',x):
            if int(x[1:]) in self.roots: return self.roots[int(x[1:])]
            opts = self.defs.get(x, set())
            checked(len(opts) == 1, f'ambiguous {x}: {opts}')
            return self.val(next(iter(opts)))
        if m := re.fullmatch(r'\(\(\*(_\d+)\)\.(\d+): .+\)(?:\[(_\d+)\])?',x):
            field = ('field',self.val(m[1]),int(m[2]))
            return ('index',field,self.val(m[3])) if m[3] else field
        if m := re.fullmatch(r'\((_\d+)\.(\d+): .+\)',x):
            v=self.val(m[1]); j=int(m[2])
            return v[j+1] if isinstance(v,tuple) and v[0]=='tuple' else ('field',v,j)
        if m := re.fullmatch(r'\(\((_\d+) as Some\)\.0: .+\)',x):
            return ('unSome',self.val(m[1]))
        if m := re.fullmatch(r'\((move .+)\)',x):
            return ('tuple',*(self.val(a) for a in m[1].split(', ')))
        if m := re.fullmatch(r'([^()]+)\((.*)\)',x):
            args=tuple(self.val(a) for a in m[2].split(', ') if a)
            if m[1].endswith((' as Deref>::deref',' as Clone>::clone')): return args[0]
            return (m[1],*args)
        return x

F=lambda obj,index: ("field",obj,index)


class Graph(Body):
    def __init__(self,d,fn,n,roots=None):
        self.cfg=code(d,fn);self.defs={};self.roots={i:"arg"+str(i) for i in range(1,n+1)}
        self.roots.update(roots or {});self.marks={}
        for ops in self.cfg.values():
            for op in ops:
                if m:=re.fullmatch(r"(_\d+) = (.+?)(?: -> .+)?;",op):
                    self.defs.setdefault(m[1],set()).add(m[2])
    def val(self,x):
        x=re.sub(r"^(?:copy |move |&mut |&)","",x)
        if m:=re.fullmatch(r"\(\*(.+)\)",x):return self.val(m[1])
        if m:=re.fullmatch(r"(.+) as (?:u8|u32|usize|&(?:mut )?\[[^]]+\]) \((?:IntToInt|PointerCoercion\(Unsize, Implicit\))\)",x):
            return self.val(m[1])
        if m:=re.fullmatch(r"\((_\d+)\[(_\d+)\]\.(\d+): [^)]+\)",x):
            return F(("index",self.val(m[1]),self.val(m[2])),int(m[3]))
        if m:=re.fullmatch(r"\((.+)\.(\d+): [^:]+\)",x):
            val=self.val(m[1]); j=int(m[2])
            return val[j+1] if isinstance(val,tuple) and val[0]=="tuple" else F(val,j)
        if m:=re.fullmatch(r"([\w:<'_>]+) \{ (.+) \}",x):
            fields=(field.split(": ",1) for field in m[2].split(", "))
            return {n:self.val(v) for n,v in fields}
        if x.startswith("compute_lmr_reduction::<") and x.endswith(")"):
            return (x.split("(",1)[0],)
        return super().val(x)
    def calls(self):
        for pc,ops in self.cfg.items():
            if m:=re.fullmatch(CALL,ops[-1]):
                yield pc,m[2],m[3].split(", ") if m[3] else []
    def sole(self,name,at,expected):
        sites=[args for _,fn,args in self.calls() if fn==name]
        checked(len(sites)==1 and self.val(sites[0][at])==expected, f"{name} arg {at}: {sites}")
    def normal(self,pc):
        t=self.cfg[pc][-1]
        if m:=re.match(r"drop\(.+\) -> \[return: bb(\d+),",t):return [int(m[1])]
        if re.search(r" -> bb\d+;$",t) and not t.startswith("goto"):return []
        return edges(t)
    def fields(self,expected):
        result=self.val("_0")
        for k,v in expected.items():checked(result[k]==v,f"{k}: {result[k]} vs {v}")
