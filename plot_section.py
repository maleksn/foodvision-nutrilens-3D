from pathlib import Path
import csv
out=Path('results/depth_diagnosis')
s=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="860" viewBox="0 0 920 860" font-family="Arial,sans-serif" fill="#173048"><rect width="920" height="860" fill="white"/>']
def text(x,y,val,size=15,color="#173048"):
    s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{val}</text>')
text(45,37,'Rice surface and estimated dish floor',26)
text(45,64,'Horizontal slice through the detected plate center. Height in cm relative to the rim.',16)
text(45,95,'Rice surface',16,'#006960')
text(200,95,'Exposed plate',16,'#556677')
text(380,95,'Modeled floor',16,'#bc471d')
text(580,95,'Dashed line = rim level',16)
for i,(name,title) in enumerate([('dav2','Depth Anything V2'),('moge2','MoGe-2'),('metric3d','Metric3D')]):
    a=list(csv.reader((out/(name+'.csv')).open()))[1:]
    a=[list(map(float,row)) for row in a]
    base=220+i*232
    text(44,base-83,title,19)
    for v in [1,.5,0,-.5,-1,-1.5,-2]:
        y=base-v*64
        text(34,y+5,str(v),14)
        style='stroke="#768c9a" stroke-dasharray="5 4"' if v==0 else 'stroke="#dde6ec"'
        s.append(f'<path d="M70 {y}H870" {style}/>')
    for j in (3,1):
        for l,r in zip(a,a[1:]):
            color='#bc471d' if j==3 else ('#006960' if l[2]>.5 else '#556677')
            s.append(f'<path d="M{470+l[0]} {base-l[j]*64:.2f} L{470+r[0]} {base-r[j]*64:.2f}" stroke="{color}" stroke-width="{2 if j==3 else 3}" stroke-linecap="round"/>')
text(70,832,'Left rim',14)
text(449,832,'Center',14)
text(804,832,'Right rim',14)
s.append('</svg>')
(out/'section.svg').write_text(''.join(s))
