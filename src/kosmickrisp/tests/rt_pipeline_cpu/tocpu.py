#!/usr/bin/env python3
"""Copyright 2026 Guesthouse contributors
SPDX-License-Identifier: MIT

tocpu.py KERNEL.ll OUT.ll: makes a kernel from the driver a function for this CPU. Nothing of its code is left out: address spaces go,
Metal's functions become calls of stand-ins, and every backward branch asks tick() first, which ends an endless run."""
import re,sys
t=open(sys.argv[1]).read()
t=re.sub(r'^target (datalayout|triple).*\n','',t,flags=re.M)
t=re.sub(r'^!.*\n','',t,flags=re.M); t=re.sub(r'^attributes .*\n','',t,flags=re.M)
t=re.sub(r' addrspace\(\d\)','',t); t=re.sub(r' #\d+','',t)
def mangle(m): return '@'+re.sub(r'[^A-Za-z0-9_]','_',m[1])
t=re.sub(r'@(air\.[\w.]+)',mangle,t)
L=t.split('\n'); out=[]; pos={}; fn=None
# order of the blocks of each function, to know a backward branch
cur=0
for i,l in enumerate(L):
    if l.startswith('define'): fn=i
    m=re.match(r'^(\d+):',l)
    if m: pos[(fn,m[1])]=i
fn=None
for i,l in enumerate(L):
    if l.startswith('define'):
        fn=i
        l=re.sub(r'\) \{$',') sanitize_address {',l.replace('define internal','define')); out.append(l); continue
    m=re.search(r'^  br label %(\d+)$',l)
    if m and pos[(fn,m[1])]<i: out.append('  call void @tick()')
    out.append(l)
    m=re.match(r'^  (%\d+) = alloca \[(\d+) x i8\]',l)
    if m: out.append('  call void @dirt(ptr %s, i64 %s)'%(m[1],m[2]))
t='\n'.join(out)
used=sorted(set(re.findall(r'^declare .*@(air_\w+)',t,flags=re.M)))
t+='\ndeclare void @tick()\ndeclare void @dirt(ptr, i64)\n'
# aggregate results and vectors of three go by pointer to the C side
defs=''
for line in re.findall(r'^declare .*@air_\w+\(.*$',t,flags=re.M):
    ty,name,args=re.fullmatch(r'declare (.+?) @(air_\w+)\((.*)\)',line.strip()).groups()
    parts=[]; depth=0; a=''
    for c in args+',':
        if c in '<{[(':depth+=1
        if c in '>}])':depth-=1
        if c==',' and not depth: parts.append(a.strip()); a=''
        else: a+=c
    parts=[p for p in parts if p]
    big=lambda x:x.startswith(('<','{'))
    d='define %s @%s(%s) {\n'%(ty,name,', '.join('%s %%a%d'%(p,k) for k,p in enumerate(parts)))
    call=[]
    if ty!='void' and big(ty): d+='  %%r = alloca %s, align 16\n'%ty; call.append('ptr %r')
    for k,p in enumerate(parts):
        if big(p): d+='  %%p%d = alloca %s, align 16\n  store %s %%a%d, ptr %%p%d, align 16\n'%(k,p,p,k,k); call.append('ptr %%p%d'%k)
        else: call.append('%s %%a%d'%('i32' if p=='i1' else p,k) if p!='i1' else 'i32 %%z%d'%k); d+='  %%z%d = zext i1 %%a%d to i32\n'%(k,k) if p=='i1' else ''
    rt='void' if ty=='void' or big(ty) else ('i32' if ty=='i1' else ty)
    d+='  %scall %s @c_%s(%s)\n'%('' if rt=='void' else '%v = ',rt,name,', '.join(call))
    if ty=='void': d+='  ret void\n'
    elif big(ty): d+='  %%o = load %s, ptr %%r, align 16\n  ret %s %%o\n'%(ty,ty)
    elif ty=='i1': d+='  %o = trunc i32 %v to i1\n  ret i1 %o\n'
    else: d+='  ret %s %%v\n'%ty
    defs+=d+'}\ndeclare %s @c_%s(%s)\n'%(rt,name,', '.join('ptr' if c.startswith('ptr') else c.split(' %')[0] for c in call))
    t=t.replace(line,'')
open(sys.argv[2],'w').write(t+defs)
print('\n'.join(used))
