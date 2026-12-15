import os, sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from core import CORE, COLS

H = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, '..', 'out', 'Supplementary File S7 - Supplementary Framework Search and Feature Matrix')
PR = os.path.join(H, '..', 'figures', 'PRISMA_other_methods_frameworks_27Oct2026.png')
inst = [l.rstrip('\n').split('\t') for l in open(os.path.join(H, 'instruments.tsv'))]
elig = [l.rstrip('\n').split('\t') for l in open(os.path.join(H, 'slr_eligible.tsv'))]
KIND = {'LIB': 'Library', 'BEN': 'Benchmark or protocol', 'SIM': 'Simulator', 'OPE': 'OPE toolkit'}
SEEDS = [("OBP", "W3126750930", 46, 19), ("iRec", "W4284699674, W4382726078", 43, 11), ("MARS-Gym", "W3092929928", 39, 12),
         ("scikit-rec", "W7214284407", 19, 0), ("Contextual Bandit Bake-off", "W2807644309", 35, 60), ("RecoGym", "W2886601525", 13, 74),
         ("RecSim", "W2972561734", 57, 80), ("DaisyRec", "W3088444111", 45, 155), ("Ferrari Dacrema et al. (2019)", "W2957191877", 45, 625),
         ("Elliot", "W3134063549", 63, 122), ("RecBole", "W3208227120", 74, 478), ("KuaiSim", "W7133187022", 0, 13),
         ("Virtual-Taobao", "W2963654596", 24, 150), ("SMPyBandits", "W2883491757", 0, 0), ("Li et al. (2011)", "W2138909795, W3190837579, W20256240", 43, 449),
         ("Vermorel and Mohri (2005)", "W1516061453", 29, 521)]

d = Document()
st = d.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
for s in d.sections:
    s.left_margin = s.right_margin = Cm(2.54); s.top_margin = s.bottom_margin = Cm(2.54)


def head(t, lvl=1):
    p = d.add_heading(t, level=lvl)
    for r in p.runs:
        r.font.name = 'Times New Roman'; r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.size = Pt(14 if lvl == 1 else 12)


def para(t, it=False):
    p = d.add_paragraph(); p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(t); r.italic = it
    return p


def cap(t):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = True; r.font.size = Pt(11)


def table(hdr, rows, widths=None, size=9):
    t = d.add_table(rows=1, cols=len(hdr)); t.style = 'Table Grid'
    for i, h in enumerate(hdr):
        c = t.rows[0].cells[i]; c.text = ''; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        sh = OxmlElement('w:shd'); sh.set(qn('w:fill'), 'D9E2F3'); c._tc.get_or_add_tcPr().append(sh)
    for row in rows:
        cs = t.add_row().cells
        for i, v in enumerate(row):
            cs[i].text = ''; r = cs[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    if widths:
        t.autofit = False
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    d.add_paragraph()
    return t


p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Supplementary File S7\nSupplementary Search for Evaluation Frameworks and the Feature Matrix'); r.bold = True; r.font.size = Pt(14)
p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run('Ojediran Alaba Bolaji, Department of Computer Science, Lagos State University\nSearches run 27 October 2026; report prepared 27 October 2026').font.size = Pt(11)

head('S7.1 Purpose')
para('The 234-study systematic literature review (SLR) searched for multi-armed bandit (MAB) recommender studies. Its search string required both a bandit term and a recommendation term, so a reusable evaluation framework that was not framed as a bandit recommender study could fall outside it. That restriction leaves a fair question open: does an existing framework already supply the combination this thesis proposes? This supplementary search answers it directly. It drops the recommendation restriction when looking for bandit benchmarks, drops the bandit restriction when looking for recommender evaluation frameworks, and adds forward and backward citation chasing from sixteen seed works that each cover part of the combination. It is reported under the other-methods arm of the PRISMA flow (Moher et al., 2009), separately from the 234-study review.')

head('S7.2 Sources and search strings')
para('OpenAlex was queried through its public works endpoint on 27 October 2026, restricted to publication years 2010 to 2026. Semantic Scholar was not reachable from the search environment and Google Scholar does not support exportable citation chasing, so OpenAlex served as the single bibliographic source for this supplementary search; that is a limitation, stated again in S7.7.')
table(['Search', 'Field', 'Boolean string', 'Records'], [
    ['SA, bandit benchmarks', 'Title and abstract', 'bandit AND (benchmark OR benchmarking OR "empirical evaluation" OR "empirical comparison" OR "evaluation framework" OR "evaluation protocol" OR "evaluation methodology" OR "bake-off" OR reproducibility OR reproducible)', '1,639'],
    ['SB, recommender evaluation', 'Title', '(recommender OR recommendation OR recommendations) AND (benchmark OR benchmarking OR "evaluation framework" OR "evaluation protocol" OR reproducibility OR reproducible OR "evaluating rigorously" OR "rigorous evaluation" OR library OR toolkit OR simulator OR simulation OR gym)', '4,572']],
    widths=[3.2, 2.4, 8.6, 1.6])
cap('Table S7.1: Seed works for citation chasing (OpenAlex identifiers, references and citing works)')
table(['Seed', 'OpenAlex ID', 'References', 'Citing works'], [[a, b, c, e] for a, b, c, e in SEEDS], widths=[5, 5.5, 2.2, 2.2])
para('Backward chasing collected the reference lists of the seeds (575 references, 463 after removing references shared between seeds). Forward chasing collected every work citing a seed (2,493 records). KuaiSim and SMPyBandits returned no reference lists in OpenAlex, and scikit-rec and SMPyBandits had no recorded citing works on the search date.')

head('S7.3 Screening and coding')
para('All records were pooled and deduplicated by DOI and by normalised title (9,167 identified, 748 duplicates). Records already among the 1,822 records of the SLR searches, or identical to a seed, were removed (255). The remaining 8,164 records were screened on title and abstract into four labels: not relevant; a candidate evaluation framework for bandits; a candidate recommender evaluation framework or evaluation study; and a candidate MAB recommender study that the SLR may have missed. A large language model produced the first-pass labels against these written criteria. Every positive label then went to a second coding stage, and the exclusions were audited on a random sample.')
para('The audit drew 200 of the 7,455 exclusions at random (seed 20261027). None of the 200 was a reusable evaluation instrument. Two were evaluation studies that the first pass should have kept (a survey of reproducibility challenges in recommender systems and a position paper on deep learning in recommender competitions), and one was a possible simulator paper. The upper 95% Wilson bound for missed instruments is therefore 1.9% of exclusions, and the point estimate for missed evaluation studies is 1.0%. Neither miss would change the matrix, because neither is an instrument.')
para('The second stage coded each of the 632 framework candidates as a library, simulator, benchmark or protocol, OPE toolkit, dataset only, evaluation study without a reusable instrument, or other, and coded seven components from the title and abstract. Two first-pass codes were corrected on inspection: the Deep Bayesian Bandits Showdown is a benchmark with a fixed problem suite, and Interpretable Evaluation for Offline Evaluation (IEOE) is a released OPE robustness procedure. The second stage retained 279 instruments; 294 evaluation studies, 31 datasets and 28 other records were excluded from the matrix.')
d.add_picture(PR, width=Cm(16))
cap('Figure S7.1: PRISMA flow, other methods, for the supplementary framework search')

head('S7.4 The seven components')
para('The matrix codes each instrument on the seven components that together form the thesis framework. A component is coded Yes when the source makes it mandatory or provides it in full, Partial when the source supplies part of it or supplies it as an option, and No when the source does not supply it. The components are: (A) a fixed set of mandatory evaluation settings that every algorithm must be run on; (B) mandatory baselines that every comparison must include; (C) a fixed statistical protocol, meaning fixed seeds and run counts with significance testing under multiplicity control; (D) a deployment-constraint metric that folds latency, budget or a business constraint into one score; (E) an offline-to-online gate, an explicit test of whether offline estimates agree with online or ground-truth performance before results are accepted; (F) a replay or estimator bias test; and (G) an open implementation.')

head('S7.5 Results')
para('No instrument in the matrix supplies the combination. Among the 40 core instruments verified against their full descriptions, no instrument supplies a full offline-to-online gate, a full fixed statistical protocol, mandatory baselines or a folded deployment-constraint metric. The most any core instrument supplies in full is two components (the Deep Bayesian Bandits Showdown: fixed settings and open code; IEOE: an estimator robustness test and open code). The closest instrument overall is TIB v1.0 (Idrisi, 2026), a propensity-logged e-commerce benchmark released on Zenodo in 2026, which supplies five components in part: two generated tiers and a semi-real tier, a 13-policy baseline leaderboard, ten-seed confidence intervals, and multi-estimator reporting with match rates. It has no multiplicity control, no constraint metric and no gate. Among the 279 screened instruments coded from abstracts, 18 state fixed settings, 2 state mandatory baselines, and none states a statistical protocol, a constraint metric, a gate or a bias test.')
cnt = {c: {'Y': 0, 'P': 0, 'N': 0} for c in COLS}
for r in CORE[:-1]:
    for i, x in enumerate(r[4]):
        cnt[COLS[i]][x] += 1
cap('Table S7.2: Coverage of each component among the 40 verified core instruments')
table(['Component', 'Yes', 'Partial', 'No'], [[c, cnt[c]['Y'], cnt[c]['P'], cnt[c]['N']] for c in COLS], widths=[7, 2, 2, 2])
para('The components exist separately. Fixed settings exist in the Bake-off, the Showdown and the simulator gyms; replay unbiasedness exists in Li et al. (2011); estimator robustness exists in IEOE; offline-to-online correlation has been measured as a one-off study (Krauth et al., 2020). What the matrix does not contain is a single instrument that makes them mandatory together and refuses to certify a comparison that fails the gate. The novelty claim is therefore a claim about the combination and the gate, not about any single ingredient.')
sec = d.add_section(WD_SECTION.NEW_PAGE); sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
cap('Table S7.3: Feature matrix for the 40 verified core instruments (Y = yes, P = partial, N = no)')
L = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
rows = []
for r in CORE:
    lacks = ', '.join(L[i] for i, x in enumerate(r[4]) if x != 'Y') or 'none'
    rows.append([r[0], r[1], 'Y' if r[3] == 'Y' else 'N'] + list(r[4]) + [lacks])
table(['Instrument', 'Source', 'Bandit or interactive'] + L + ['Lacks (not full)'], rows,
      widths=[5.5, 4.6, 1.6] + [1.0] * 7 + [4.0], size=8)
para('Column key: A mandatory settings; B mandatory baselines; C fixed statistical protocol; D deployment-constraint metric; E offline-to-online gate; F replay or estimator bias test; G open implementation. The full matrix of all 295 instruments, with the first-pass coding of the 279 screened instruments and DOIs, is in the accompanying workbook (Sheet 2).')

sec = d.add_section(WD_SECTION.NEW_PAGE); sec.orientation = WD_ORIENT.PORTRAIT
sec.page_width, sec.page_height = sec.page_height, sec.page_width
head('S7.6 Records that the SLR may have missed')
para('The screening flagged 77 records as candidate MAB recommender studies that are not among the 1,822 SLR records. Most came from forward citation chasing (51) and from the bandit-benchmark search (23). Several are clearly eligible on their face, for example Online Clustering of Bandits (2014) and Efficient Thompson Sampling for Online Matrix-Factorization Recommendation (2015); several are not, such as a mobile service robot study. These records were not added to the 234-study corpus, because adding them requires the full two-screener protocol and would change every corpus statistic. They are listed in Sheet 4 and referred to the next SLR update. Their existence is itself a recall finding: the SLR string depended on the phrase multi-armed bandit, and studies that describe the same method as explore and exploit, Thompson sampling or online learning without that phrase escaped it.')

head('S7.7 Limitations')
para('Three limitations apply. First, OpenAlex was the only bibliographic source, so its coverage of venues and abstracts bounds the search; 75 of the 566 recommender framework candidates had no abstract. Second, first-pass screening and coding were language-model assisted; the audit bounds the miss rate for instruments but does not eliminate it, and the 239 non-core instruments carry abstract-level codes that understate components described only in full texts or documentation. Third, the core codes for the seeds rest on their published descriptions; a component present in undocumented code would not be credited.')

d.add_heading('References', level=1)
REF = ['Bietti, A., Agarwal, A., & Langford, J. (2018). A contextual bandit bake-off. arXiv. https://doi.org/10.48550/arxiv.1802.04064',
       'Idrisi, M. T. (2026). TIB v1.0: Timeline Intervention Benchmark: Propensity-logged benchmarks for e-commerce intervention bandits. Zenodo. https://doi.org/10.5281/zenodo.20651685',
       'Krauth, K., Dean, S., Zhao, A., Guo, W., Curmei, M., Recht, B., & Jordan, M. I. (2020). Do offline metrics predict online performance in recommender systems? arXiv. https://doi.org/10.48550/arxiv.2011.07931',
       'Li, L., Chu, W., Langford, J., & Wang, X. (2011). Unbiased offline evaluation of contextual-bandit-based news article recommendation algorithms. In Proceedings of WSDM 2011 (pp. 297-306). https://doi.org/10.1145/1935826.1935878',
       'Moher, D., Liberati, A., Tetzlaff, J., & Altman, D. G. (2009). Preferred reporting items for systematic reviews and meta-analyses: The PRISMA statement. PLoS Medicine, 6(7), e1000097. https://doi.org/10.1371/journal.pmed.1000097',
       'Riquelme, C., Tucker, G., & Snoek, J. (2018). Deep Bayesian bandits showdown: An empirical comparison of Bayesian deep networks for Thompson sampling. arXiv. https://doi.org/10.48550/arxiv.1802.09127',
       'Saito, Y., Udagawa, T., Kiyohara, H., Mogi, K., Narita, Y., & Tateno, K. (2021). Evaluating the robustness of off-policy evaluation. In Proceedings of RecSys 2021. https://doi.org/10.1145/3460231.3474245',
       'Vermorel, J., & Mohri, M. (2005). Multi-armed bandit algorithms and empirical evaluation. In Machine Learning: ECML 2005 (LNCS 3720, pp. 437-448). https://doi.org/10.1007/11564096_42']
for x in REF:
    p = d.add_paragraph(x); p.paragraph_format.left_indent = Cm(1.27); p.paragraph_format.first_line_indent = Cm(-1.27)
p = d.add_paragraph('The sources of the remaining instruments are identified by DOI in Table S7.3 and in the workbook.')
d.save(OUT + '.docx')

# workbook
wb = Workbook(); hdrfont = Font(bold=True); fill = PatternFill('solid', fgColor='D9E2F3')
def sheet(ws, hdr, rows, widths):
    ws.append(hdr)
    for c in ws[1]:
        c.font = hdrfont; c.fill = fill; c.alignment = Alignment(wrap_text=True, vertical='top')
    for r in rows: ws.append(r)
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    ws.freeze_panes = 'A2'
ws = wb.active; ws.title = '1 Read me'
for line in ['Supplementary File S7 workbook: supplementary framework search (27 October 2026)',
             'Sheet 2: feature matrix of all 295 instruments (279 screened + 16 seeds) plus the thesis framework.',
             'Codes: Y yes, P partial, N no. Core rows were verified against full descriptions; screened rows carry first-pass abstract codes (1 = stated, 0 = not stated).',
             'Components: A mandatory settings; B mandatory baselines; C fixed statistical protocol; D deployment-constraint metric; E offline-to-online gate; F replay or estimator bias test; G open implementation.',
             'Sheet 3: PRISMA other-methods counts. Sheet 4: 77 candidate MAB recommender studies referred to the next SLR update. Sheet 5: exclusion audit.']:
    ws.append([line])
ws.column_dimensions['A'].width = 140
ws = wb.create_sheet('2 Feature matrix')
rows = []
for r in CORE:
    rows.append([r[0], r[1], r[2], 'Core, verified', 'Y' if r[3] == 'Y' else 'N'] + list(r[4]) + [', '.join(L[i] for i, x in enumerate(r[4]) if x != 'Y') or 'none', r[5]])
cored = {r[2] for r in CORE if r[2]}
for x in inst:
    i, y, k, it, f, nm, doi, t = x
    if doi in cored or i in ('1917', '1774'):
        continue
    codes = ['Y' if c == '1' else 'N' for c in f]
    rows.append([nm or t, t + ' (' + y + ')', doi, 'Screened, abstract code: ' + KIND.get(k, k), 'Y' if it == '1' else 'N'] + codes + [', '.join(L[j] for j, c in enumerate(codes) if c != 'Y'), ''])
sheet(ws, ['Instrument', 'Source or title', 'DOI', 'Coding basis', 'Bandit or interactive'] + L + ['Lacks', 'Note'], rows, [30, 50, 30, 30, 10] + [5] * 7 + [16, 60])
ws = wb.create_sheet('3 PRISMA counts')
sheet(ws, ['Stage', 'n'], [['SA bandit benchmarks', 1639], ['SB recommender evaluation', 4572], ['Backward citation chasing', 463], ['Forward citation chasing', 2493],
                           ['Total identified', 9167], ['Duplicates removed', 748], ['Already in SLR records or seeds', 255], ['Screened', 8164], ['Excluded at screening', 7455],
                           ['Framework candidates', 632], ['Candidate MAB recommender studies (referred)', 77], ['Excluded at coding: study', 294], ['Excluded at coding: dataset', 31],
                           ['Excluded at coding: other', 28], ['Instruments coded from screening', 279], ['Seed works', 16], ['Instruments in matrix', 295], ['Core verified', 40]], [50, 10])
ws = wb.create_sheet('4 Referred to SLR update')
sheet(ws, ['Year', 'DOI', 'Title'], [[int(a), b, c] for a, b, c in elig], [8, 40, 110])
ws = wb.create_sheet('5 Exclusion audit')
sheet(ws, ['Item', 'Value'], [['Exclusions', 7455], ['Random sample (seed 20261027)', 200], ['Instruments missed', 0], ['Possible simulator paper', 1],
                              ['Evaluation studies missed', 2], ['Missed study 1', 'Reproducibility Challenges, Solutions, and Future Directions in Recommender Systems: A Survey'],
                              ['Missed study 2', 'Why Are Deep Learning Models Not Consistently Winning Recommender Systems Competitions Yet?'],
                              ['Possible simulator', 'When Headlines Meet Minds: Empowering News Recommendations with Social Simulator'],
                              ['Upper 95% Wilson bound, instruments missed', '1.9%']], [45, 100])
wb.save(OUT + '.xlsx')
print('ok', len(rows))
