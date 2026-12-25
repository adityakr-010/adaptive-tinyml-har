"""Exercise linked Cortex-M4F allocator and inference with real chronological windows."""
from elftools.elf.elffile import ELFFile
from unicorn import *
from unicorn.arm_const import *
from equivalence import windows
import itertools,json,struct,numpy as np
from pathlib import Path
out={}
for seed in (17,43):
 with open(f'build/bare-{seed}-3/fw.elf','rb') as f:
  elf=ELFFile(f);sym={s.name:s['st_value'] for s in elf.get_section_by_name('.symtab').iter_symbols()}
  u=Uc(UC_ARCH_ARM,UC_MODE_THUMB);u.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M4)
  for a,n in [(0x08000000,524288),(0x20000000,131072),(0xe0000000,1048576)]:u.mem_map(a,n)
  for s in elf.iter_segments():
   if s['p_type']=='PT_LOAD' and s['p_filesz']:u.mem_write(s['p_vaddr'],s.data())
  u.reg_write(UC_ARM_REG_C1_C0_2,0xf00000);u.reg_write(UC_ARM_REG_FPEXC,0x40000000)
  def call(pc,*args):
   sp=sym['_estack']-32;end=0x0807ff00;u.reg_write(UC_ARM_REG_SP,sp);u.reg_write(UC_ARM_REG_LR,end|1)
   for reg,arg in zip((UC_ARM_REG_R0,UC_ARM_REG_R1,UC_ARM_REG_R2,UC_ARM_REG_R3),args):u.reg_write(reg,int(arg))
   if len(args)>4:u.mem_write(sp,struct.pack('<II',*args[4:]))
   u.emu_start(pc|1,end,timeout=10000000);assert u.reg_read(UC_ARM_REG_PC)==end
   return u.reg_read(UC_ARM_REG_R0)
  for name in ('.preinit_array','.init_array'):
   sec=elf.get_section_by_name(name)
   if sec:
    for (a,) in struct.iter_unpack('<I',sec.data()):call(a)
  arena=call(sym['init_net']);assert 0<arena<=12288;labels=[];margins=[]
  p=sym['_ebss']+32
  for reset,y,x in itertools.islice(windows(),160):
   u.mem_write(sym['w'],x.astype('<f4').tobytes());labels.append(call(sym['classify'],sym['w'],0,reset,p,p+64,p+168));margins.append(struct.unpack('<i',u.mem_read(p+168,4))[0])
  out[seed]=dict(arena_used=arena,labels=labels,margins=margins)
Path('results/arm-smoke.json').write_text(json.dumps(out))
