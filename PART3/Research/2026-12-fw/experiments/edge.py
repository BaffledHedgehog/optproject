"""Asymmetric edge. Exact limiting recursion and direct run in stable coordinates."""
import math
from math import e,sqrt,hypot
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1]
A=.3*sqrt(2)
B=.7*sqrt(2)
M=e*(1+sqrt(.5))
rho=1-1/M
u=(rho*rho/A-(1+rho)/B)/(1+rho+rho*rho)
u0=u
D=0
for v in [A,-B,-B]:
    assert v*u<0
    D+=(1/v**2-u/v)/3
    u=rho*u+(1-rho)/v
assert abs(u0-u)<1.e-14
target=M/D
print('kh limit',target,'D',D)
def edge(a,b,kmax):
    # z=third coordinate, t=(x1-x2-.4)/sqrt(2) is tangential error.
    # x1=.7-z/2+t/sqrt(2), x2=.3-z/2-t/sqrt(2).
    t=(a-b-.4)/sqrt(2)
    z=1-a-b
    assert min(a,b,z)>0
    count=0
    since=0
    records=[]
    for k in range(kmax+1):
        chosen=A if t<=0 else -B
        assert t<0 or t>0 or chosen==A
        count+=int(t<=0)
        if k>=kmax-299:since+=int(t<=0)
        p2=(1+z)**2/2+t*t+z*z
        r2=(chosen-t)**2+1.5*z*z
        gap=z/2+1.5*z*z+t*(t-chosen)
        h=z/2+.75*z*z+.5*t*t
        step=gap/(e*(1+sqrt(p2))*r2)
        assert 0<step<1 and gap>=h
        if k in [10,100,1000,10000,100000] or k>=kmax-5:
            records.append([a,b,k,k*h,k*gap,k*gap/(2*sqrt(p2)*r2),count/(k+1),target])
        t+=step*(chosen-t)
        z*=1-step
    assert since==100 and abs(k*h-target)<.00025
    print(a,b,k*h,'samples on A in last 300',since)
    return records
if __name__=='__main__':
    with (root/'results/edge.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['x1','x2','k','kh','kG','k_lambda','freq_A','lim_kh'])
        for a,b in [(.2,.3),(.7,.1),(.1,.2)]:
            writer.writerows(edge(a,b,1000000))
