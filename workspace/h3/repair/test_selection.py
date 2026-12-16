from compare import choose
old=dict(外观='通过',动作='通过',机位='异常',warnings=[],film='old')
new=dict(old,film='new',机位='通过')
assert choose([old,new])[0]==new
for row in [dict(new,机位='异常'),dict(new,机位='待核'),dict(new,外观='待核'),dict(new,warnings=['静音']),dict(new,动作='异常')]:
    assert choose([old,row])[0]==old
assert choose([new,dict(new,film='same')])[0]==new
print('PASS clear improvement, ties, regressions, uncertainty and technical issues')
