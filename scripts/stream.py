"""Stream raw PAMAP2 Protocol records to the Nucleo. Run with --help."""
import argparse,csv,struct,time,zlib
from pathlib import Path
import numpy as np
import serial
CODES=[1,2,3,4,5,6,7,12,13,16,17,24]
NAMES=['lying','sitting','standing','walking','running','cycling','Nordic walking','ascending stairs','descending stairs','vacuum cleaning','ironing','rope jumping']
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--port',required=True)
 a.add_argument('--records',nargs='+',default=['sample/subject105_excerpt.dat'])
 a.add_argument('--csv',default='results/replay.csv')
 a.add_argument('--realtime',action='store_true')
 a.add_argument('--clock-hz',type=int,default=180000000,help='Configured MCU SYSCLK in Hz (overridden if boot R,<arena>,<hz> is received)')
 v=a.parse_args()
 seq=0;correct=0;total=0;clock_hz=v.clock_hz
 with serial.Serial(v.port,460800,timeout=10) as dev,open(v.csv,'w',newline='') as f:
  def packet(kind,t,row):
   nonlocal seq,clock_hz
   data=struct.pack('<BId40f',kind,seq,t,*row);start=time.perf_counter_ns();dev.write(b'\xa5\x5a'+data+struct.pack('<I',zlib.crc32(data)))
   while True:
    r=dev.readline().decode().strip().split(',')
    if r[0]=='R':
     if len(r)>=3 and r[2].isdigit():
      clock_hz=int(r[2])
      print(f'Board ready: arena={r[1]} B, sysclk={clock_hz/1e6:.2f} MHz',flush=True)
     continue
    break
   if r[0] not in ('A','P') or len(r)<2 or int(r[1])!=seq:raise RuntimeError(f'Frame {seq}: reply {r}; check COM port, flashed image and reset board.')
   seq+=1;return r,time.perf_counter_ns()-start
  w=csv.writer(f);w.writerow('file sequence timestamp truth prediction margin cycles processing_ms feature_cycles router_ema_cycles deferred_cycles tcn_cycles smoother_cycles buffer_cycles roundtrip_ns'.split())
  channels=[2]+[3+17*s+i for s in range(3) for i in range(13)]
  for path in v.records:
   last=None;end=None;deadline=time.monotonic()
   with open(path) as inp:
    for line in inp:
     d=np.fromstring(line,sep=' ');t=float(np.float32(d[0]));y=int(d[1])
     if y not in CODES:last=None;continue
     if last is None or y!=last[1] or abs(t-last[0]-.01)>.001:packet(1 if end is None or t+1.99-end>1.5 else 2,t,[0]*40)
     last=(t,y)
     if v.realtime:time.sleep(max(0,deadline-time.monotonic()));deadline+=.01
     r,elapsed=packet(0,t,d[channels])
     if r[0]=='P':
      end=t;label=int(r[2]);m=int(r[3]);cy=int(r[4]);total+=1;correct+=int(CODES[label]==y)
      ms=cy/(clock_hz/1000.0)
      w.writerow([Path(path).name,r[1],t,y,CODES[label],m,cy,ms,*r[5:],elapsed])
      print(f'{t:.2f}s prediction={NAMES[label]} truth={NAMES[CODES.index(y)]} margin={m} processing={ms:.3f}ms ({cy} cy @ {clock_hz/1e6:.0f}MHz)',flush=True)
 print(f'{correct}/{total} correct; {v.csv}')
if __name__=='__main__':main()
