import base64,sys
for l in open(sys.argv[1]):
    if l.startswith('FILE '):
        _,f,b=l.split(); open(f,'wb').write(base64.b64decode(b))
