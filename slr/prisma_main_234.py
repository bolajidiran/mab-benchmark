W=1370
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
def arrow(x1,y1,x2,y2):
    o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1f3b57" stroke-width="1.5" marker-end="url(#a)"/>')
def line(x1,y1,x2,y2): o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1f3b57" stroke-width="1.5"/>')
def phase(y,h,t):
    o.append(f'<rect x="10" y="{y}" width="32" height="{h}" rx="4" fill="#dce8f3" stroke="#1f3b57" stroke-width="1"/>')
    cy=y+h/2; o.append(f'<text transform="translate(31,{cy}) rotate(-90)" text-anchor="middle" font-weight="bold">{t}</text>')
H=1162
# identification
o.append(f'<text x="{W/2}" y="26" text-anchor="middle" font-size="16" font-weight="bold">PRISMA flow diagram: evaluation of multi-armed bandit (MAB) recommender systems</text>')
o.append(f'<text x="{W/2}" y="46" text-anchor="middle" font-size="12" fill="#444">Databases and Google Scholar records deduplicated together, then screened by two reviewers</text>')
phase(60,250,'Identification')
box(60,60,330,130,['Records identified from databases (n = 1,182)',('Semantic Scholar S1–S7 (n = 766)',0,8),('IEEE Xplore (n = 262)',0,8),('ACM Digital Library (n = 81)',0,8),('arXiv (n = 64)',0,8),('PubMed (n = 9)',0,8)])
box(410,60,330,130,['Records identified from other methods (n = 640)',('Google Scholar, review strings G1–G10:',0,8),('G1 = 130, G2 = 80, G3 = 90, G4 = 80,',0,8),('G5 = 80, G6 = 70, G7 = 60, G8 = 30,',0,8),('G9 = 14, G10 = 6',0,8)])
line(225,190,225,245); line(575,190,575,245); line(225,245,575,245); arrow(400,245,400,258)
box(235,260,330,48,['Total records identified (n = 1,822)'],fill='#f4f8fb')
box(640,252,400,64,['Records removed before screening',('Duplicate records removed, EC9 (n = 597)',0,8),('DOI, arXiv ID, exact and near-identical title',0,8)])
arrow(565,284,638,284)
arrow(400,308,400,348)
# screening
phase(330,640,'Screening')
box(235,350,330,48,['Records screened, title and abstract','(n = 1,225)'])
box(640,330,400,130,['Records excluded (n = 468)',('EC1 bandit applied outside recommendation (n = 244)',0,8),('EC2 no bandit policy (n = 199)',0,8),('EC5 secondary or non-scholarly material (n = 21)',0,8),('IC5 published before 2010 (n = 3)',0,8),('EC4 no extractable performance quantity (n = 1)',0,8)])
arrow(565,374,638,374)
arrow(400,398,400,498)
box(235,500,330,48,['Reports sought for retrieval','(n = 757)'])
box(640,480,400,130,['Reports not retrieved, EC8 (n = 242)',('Paywalled, no open-access copy (n = 106)',0,8),('No open-access copy found (n = 81)',0,8),('Open-access link listed but failed (n = 52)',0,8),('Only a wrong or unverified copy (n = 2)*',0,8),('Withdrawn (n = 1)',0,8)])
arrow(565,524,638,524)
arrow(400,548,400,648)
box(235,650,330,48,['Reports assessed for eligibility, full text','(n = 515)'])
L=['Reports excluded (n = 282)',
('First screener, protocol criteria (n = 133)',1,0),
('EC1 no recommendation setting or data (n = 56)',0,10),('EC13 simulation only; data or method unavailable (n = 31)',0,10),
('EC6 thesis, abstract or slides only (n = 16)',0,10),('EC2 no bandit policy (n = 10)',0,10),('EC12 no comparator or baseline (n = 9)',0,10),
('EC7 not in English (n = 7)',0,10),('EC3 pure regret theory, no experiment (n = 3)',0,10),('EC4 no performance quantity (n = 1)',0,10),
('Second screener (n = 149)',1,0),
('No accessible dataset or released simulation (n = 69)',0,10),('Not related to MAB recommender systems (n = 56)',0,10),
('MAB not applied within a recommender (n = 10)',0,10),('Metrics or outcomes not documented (n = 7)',0,10),
('Recommender without an MAB component (n = 2)',0,10),('Secondary study, review or survey, EC5 (n = 4)',0,10),('No experimental implementation (n = 1)',0,10)]
box(640,630,400,20+17*len(L)+6,L)
arrow(565,674,638,674)
arrow(400,698,400,1000)
o.append('<text x="410" y="850" font-size="12" fill="#444">First screener includes (n = 383)</text>')
# included
phase(985,75,'Included')
box(235,1002,330,64,['Studies included in the review (n = 234)',('Via databases and Google Scholar (n = 233)',0,8),('Via other methods (n = 1)',0,8)],fill='#e6f2e6',stroke='#2d6a2d')
o.append('<text x="1210" y="78" text-anchor="middle" font-weight="bold" fill="#1f3b57">Other methods</text>')
box(1065,90,290,82,['Report identified incidentally',('during full-text retrieval (n = 1)',0,8),('Guo (2025), ITM Web of Conferences,',0,8),('78, 03019',0,8)],fill='#fbf7ee',stroke='#8a6d1f')
arrow(1210,172,1210,498)
box(1065,500,290,48,['Reports sought for retrieval (n = 1)'],fill='#fbf7ee',stroke='#8a6d1f')
o.append('<text x="1200" y="585" text-anchor="end" font-size="12" fill="#444">Reports not retrieved (n = 0)</text>')
arrow(1210,548,1210,648)
box(1065,650,290,48,['Reports assessed for eligibility (n = 1)'],fill='#fbf7ee',stroke='#8a6d1f')
o.append('<text x="1200" y="760" text-anchor="end" font-size="12" fill="#444">Reports excluded (n = 0)</text>')
line(1210,698,1210,1034); arrow(1210,1034,567,1034)
o.append(f'<text x="60" y="1090" font-size="11.5" fill="#333">A report is included only when both screeners include it. Cohen\'s kappa: Stage 1 = 0.56 (n = 1,102 records); Stage 2 = 0.45 (n = 516 reports).</text>')
o.append(f'<text x="60" y="1107" font-size="11.5" fill="#333">Protocol amended 21 Oct 2026 (EC12 comparator required; EC13 simulation-only kept only with available data and method). Pass 3 and EC5 review exclusions: 26 Oct 2026.</text>')
o.append(f'<text x="60" y="1124" font-size="11.5" fill="#333">* Record SS-744 (Saito et al., 2021) retrieved the wrong PDF; its intended report is already included as study 972. The PDF actually obtained, Guo (2025), met all criteria and is reported under other methods (study 1008).</text>')
o.append('<text x="60" y="1141" font-size="11.5" fill="#333">Search dates: databases first searched on 23 March 2024; search expanded and re-run on 22 October 2026. The expanded search of 22 October 2026 is the one reported.</text>')
svg=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#111">
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1f3b57"/></marker></defs>
<rect width="{W}" height="{H}" fill="#ffffff"/>
{chr(10).join(o)}
</svg>'''
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'out'); _os.makedirs(_out,exist_ok=True)
open(_os.path.join(_out,'PRISMA_MAB_SLR_234_26Oct2026.svg'),'w').write(svg)
