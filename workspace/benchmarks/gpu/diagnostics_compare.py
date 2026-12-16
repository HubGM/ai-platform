import pathlib,re,json,argparse
parser=argparse.ArgumentParser();parser.add_argument('logdir',type=pathlib.Path);args=parser.parse_args();root=args.logdir
before=pathlib.Path('/lfs1/users/chyan/ai-platform/logs/setup/gpu-before.txt')
after=root/'gpu-diagnostics-after.txt'
if not after.exists():raise SystemExit('Final GPU snapshot not ready')
def parse(path):
 result={}
 for pci,body in re.findall(r'^GPU ([^\n]+)\n(.*?)(?=^GPU |\Z)',path.read_text(),re.M|re.S):
  values={};stack=[]
  for line in body.splitlines():
   if not line.strip():continue
   indent=len(line)-len(line.lstrip())
   while stack and stack[-1][0]>=indent:stack.pop()
   if ':' in line:
    key,value=line.strip().split(':',1)
    values['/'.join([k for i,k in stack]+[key.strip()])]=value.strip()
   else:stack.append((indent,line.strip()))
  result[pci]=values
 return result
b=parse(before);a=parse(after);comparison={}
for pci,values in a.items():
 prev=b[pci];keep={}
 for key,value in values.items():
  if key.startswith(('ECC Mode/','ECC Errors/','Retired Pages/','Remapped Rows/')) or key in ['Clocks Event Reasons Counters/HW Thermal Slowdown','Clocks Event Reasons Counters/SW Thermal Slowdown','GPU Power Readings/Current Power Limit','GPU Power Readings/Default Power Limit']:
   keep[key]={'before':prev.get(key),'after':value,'changed':prev.get(key)!=value}
 comparison[pci]=keep
result={'before_file':str(before),'after_file':str(after),'notes':['ECC Disabled and N/A error counters do not establish a zero hardware ECC-error count.','Software GEMM and VRAM checks are reported separately.','SW Power Cap is expected under the default 300W power limit and is not thermal throttling.','No ECC, power, clock, driver or BIOS configuration was changed.'],'gpus':comparison}
(root/'diagnostics-comparison.json').write_text(json.dumps(result,indent=2))
for pci,values in comparison.items():
 print(pci,'ECC',values.get('ECC Mode/Current'), 'changed',[(k,v) for k,v in values.items() if v['changed']])
