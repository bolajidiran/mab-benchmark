W=1180; H=980
o=[]
def box(x,y,w,h,lines,bold_first=True,fill='#ffffff',stroke='#1f3b57'):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
    ty=y+20
    for i,l in enumerate(lines):
        b=False; ind=0
        if isinstance(l,tuple): l,b,ind=l
        elif i==0 and bold_first: b=True
        o.append(f'<text x="{x+12+ind}" y="{ty}" font-weight="{"bold" if b else "normal"}">{l}</text>')
        ty+=17
def arrow(x1,y1,x2,y2): o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1f3b57" stroke-width="1.5" marker-end="url(#a)"/>')
def line(x1,y1,x2,y2): o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1f3b57" stroke-width="1.5"/>')
def phase(y,h,t):
    o.append(f'<rect x="10" y="{y}" width="32" height="{h}" rx="4" fill="#fbf7ee" stroke="#8a6d1f" stroke-width="1"/>')
    cy=y+h/2; o.append(f'<text transform="translate(31,{cy}) rotate(-90)" text-anchor="middle" font-weight="bold">{t}</text>')
F='#fbf7ee'; S='#8a6d1f'
o.append(f'<text x="{W/2}" y="26" text-anchor="middle" font-size="16" font-weight="bold">PRISMA flow diagram, other methods: supplementary search for evaluation frameworks</text>')
o.append(f'<text x="{W/2}" y="46" text-anchor="middle" font-size="12" fill="#444">OpenAlex searches and citation chasing run on 27 October 2026; reported separately from the 234-study review</text>')
phase(60,250,'Identification')
box(60,60,250,98,['Bandit benchmarks, SA',('no recommendation restriction',0,8),('title and abstract, 2010 to 2026',0,8),('(n = 1,639)',0,8)],fill=F,stroke=S)
box(325,60,250,98,['Recommender evaluation, SB',('no bandit restriction',0,8),('title, 2010 to 2026',0,8),('(n = 4,572)',0,8)],fill=F,stroke=S)
box(590,60,250,98,['Backward citation chasing',('reference lists of 16 seed',0,8),('works (n = 463)',0,8)],fill=F,stroke=S)
box(855,60,270,98,['Forward citation chasing',('works citing the 16 seeds',0,8),('(n = 2,493)',0,8)],fill=F,stroke=S)
for x in (185,450,715,990): line(x,158,x,200)
line(185,200,990,200); arrow(450,200,450,222)
box(285,224,330,48,['Total records identified (n = 9,167)'],fill=F,stroke=S)
box(660,226,470,82,['Records removed before screening (n = 1,003)',('Duplicates across the four sources (n = 748)',0,8),('Already among the 1,822 SLR records or seed works',0,8),('(n = 255: 246 SLR, 15 seeds, 6 both)',0,8)])
arrow(615,248,658,248)
arrow(450,272,450,338)
phase(320,470,'Screening')
box(285,340,330,48,['Records screened, title and abstract','(n = 8,164)'],fill=F,stroke=S)
box(660,330,470,82,['Records excluded (n = 7,455)',('Not an evaluation framework, benchmark, simulator',0,8),('or evaluation study (audit of 200: no instrument',0,8),('missed; 2 evaluation studies missed)',0,8)])
arrow(615,364,658,364)
arrow(450,388,450,458)
box(285,460,330,64,['Candidates (n = 709)',('Framework candidates (n = 632)',0,8),('MAB recommender studies (n = 77)',0,8)],fill=F,stroke=S)
box(660,452,470,82,['Referred to the next SLR update (n = 77)',('Candidate MAB recommender studies, not added',0,8),('to the 234-study corpus (list in Supplementary',0,8),('File S7, Sheet 4)',0,8)])
arrow(615,494,658,494)
arrow(450,524,450,598)
box(285,600,330,48,['Framework candidates coded','(n = 632)'],fill=F,stroke=S)
box(660,576,470,98,['Excluded at coding (n = 353)',('Evaluation study without a reusable instrument',0,8),('(n = 294)',0,8),('Dataset only (n = 31); other (n = 28)',0,8)])
arrow(615,624,658,624)
arrow(450,648,450,818)
phase(800,90,'Included')
box(285,820,330,64,['Instruments in the feature matrix (n = 295)',('Coded from the screening (n = 279)',0,8),('Seed works (n = 16)',0,8)],fill='#e6f2e6',stroke='#2d6a2d')
box(660,800,470,98,['Coding of the matrix',('All 295 coded on seven components;',0,8),('40 core instruments verified against',0,8),('full descriptions (Table S7.3)',0,8)])
arrow(615,850,658,850)
o.append(f'<text x="60" y="925" font-size="11.5" fill="#333">Seeds: OBP, iRec, MARS-Gym, scikit-rec, the Contextual Bandit Bake-off, RecoGym, RecSim, DaisyRec, Ferrari Dacrema et al. (2019), Elliot, RecBole, KuaiSim, Virtual-Taobao,</text>')
o.append(f'<text x="60" y="942" font-size="11.5" fill="#333">SMPyBandits, Li et al. (2011) and Vermorel and Mohri (2005). First-pass screening and coding were language-model assisted; included instruments and an audit sample were checked.</text>')
svg=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#111">
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1f3b57"/></marker></defs>
<rect width="{W}" height="{H}" fill="#ffffff"/>
{chr(10).join(o)}
</svg>'''
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'out'); _os.makedirs(_out,exist_ok=True)
open(_os.path.join(_out,'PRISMA_other_methods_frameworks_27Oct2026.svg'),'w').write(svg)
