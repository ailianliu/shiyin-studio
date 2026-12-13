from pathlib import Path
import math
out=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 280" fill="none">
<defs>
 <linearGradient id="t"><stop stop-color="#c9a8ff" stop-opacity="0"/><stop offset=".3" stop-color="#b8adff"/><stop offset=".55" stop-color="#8b78ff"/><stop offset=".73" stop-color="#ff9ec4"/><stop offset=".94" stop-color="#ffe8a8"/></linearGradient>
 <linearGradient id="plate" x1="0" x2="1" y1="1" y2="0"><stop stop-color="#151234"/><stop offset=".5" stop-color="#09071c"/><stop offset="1" stop-color="#362958"/></linearGradient>
 <linearGradient id="rim" x1="0" x2="1" y1=".55" y2=".1"><stop stop-color="#ae99ff"/><stop offset=".35" stop-color="#51467c"/><stop offset="1" stop-color="#f0bae6"/></linearGradient>
 <linearGradient id="label" x1=".1" x2=".9" y1=".9" y2="0"><stop stop-color="#6a46fa"/><stop offset=".42" stop-color="#c985ff"/><stop offset=".7" stop-color="#ff9a91"/><stop offset="1" stop-color="#ffda88"/></linearGradient>
 <radialGradient id="glow"><stop stop-color="#ffa794" stop-opacity=".85"/><stop offset=".58" stop-color="#f490d0" stop-opacity=".45"/><stop offset="1" stop-color="#d486fd" stop-opacity="0"/></radialGradient>
 <clipPath id="c"><circle r="69"/></clipPath>
 <filter id="blur"><feGaussianBlur stdDeviation="15"/></filter>
</defs>
<ellipse cx="730" cy="118" rx="300" ry="223" fill="url(#glow)"/>
''']
for i in range(64):
    y=i*2.15
    out.append(f'<path d="M-45 {215+y} C195 {236+y*1.1} 291 {42+y*.25} 424 {159+y*.73} S620 {239-y*.81} 925 {8+y*1.21}" stroke="url(#t)" stroke-opacity="{.45+i*.005:.3f}" stroke-width=".8"/>')
out.append('''<g fill="#fff5d6"><path d="M378 60q2 12 12 13-11 1-12 13-2-12-12-13 10-1 12-13"/><path d="M472 37q1 6 7 7-6 1-7 7-1-6-7-7 6-1 7-7"/><circle cx="271" cy="131" r="1.5"/><circle cx="424" cy="106" r="1.8"/><circle cx="335" cy="42" r="1"/></g>
<g transform="translate(674 188) rotate(-12)">
<circle r="202" fill="#140932" opacity=".85" transform="translate(-15 24)" filter="url(#blur)"/>
<circle r="196" fill="url(#plate)" stroke="url(#rim)" stroke-width="2.2"/>
''')
def pt(angle,r=193):
    return f'{math.cos(math.radians(angle))*r:.2f} {math.sin(math.radians(angle))*r:.2f}'
for center,width,col,alpha in [(65,36,'#b09eff',.42),(245,42,'#cfbdff',.45),(135,19,'#ffb0d2',.18),(315,26,'#ffbddc',.32),(192,20,'#857cff',.11),(12,20,'#a496ff',.17)]:
    for i in range(-40,40):
        a=center+i*width/40
        op=(1-abs(i)/40)**2*alpha
        out.append(f'<path d="M0 0L{pt(a)} {pt(a+width/40+.19)}Z" fill="{col}" opacity="{op:.3f}"/>')
for i in range(73):
    r=76+i*1.59
    color='#080719' if i%2==0 else '#dac9ff'
    out.append(f'<circle r="{r:.1f}" stroke="{color}" stroke-width=".74" opacity="{.54 if i%2==0 else .16}"/>')
for r in (85,105,142,174,193):
    out.append(f'<circle r="{r}" stroke="#09081e" stroke-width="2.4" opacity=".75"/><circle r="{r+1.5}" stroke="#e9deff" stroke-width=".65" opacity=".35"/>')
out.append('''<circle r="70" fill="url(#label)" stroke="#161024" stroke-width="3"/>
<g clip-path="url(#c)">
<circle cx="23" cy="-23" r="24" fill="#fff6bf"/>
<path fill="#ffad98" d="M-70 17 Q-36 -24 12 -9 T70 -23 V70 H-70Z"/>
<path fill="#fc82ab" d="M-70 -18 Q-44 -21 9 3 T70 -3 V70 H-70Z"/>
<path fill="#aa67e7" d="M-70 30 Q-22 4 3 10 T75 -4V70 H-70Z"/>
<path fill="#7e50e4" d="M-70 19 Q-48 7 -5 23 T75 16V70 H-70Z"/>
<path fill="#4b36ac" d="M-70 42 Q-20 47 14 35 T75 34V70 H-70Z"/>
<circle r="62" stroke="#fff9f5" opacity=".58" stroke-width=".8"/></g>
<circle r="8.2" fill="#190d38" stroke="#ffdede" stroke-width="1.2"/>
</g></svg>''')
Path('web/record.svg').write_text(''.join(out),encoding='utf8')
