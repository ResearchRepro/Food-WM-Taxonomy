import os, re, json, zipfile, hashlib, io, csv, math, sys, time, platform, itertools, unicodedata, warnings, importlib.metadata as im
from collections import Counter, defaultdict
from textwrap import shorten
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
CFG = {
    # Versioning & Google Drive path
    'VERSION': 'FWM-2.0.0',
    'DRIVE_FOLDER': 'Academic/Food WM Taxonomy',
    'ZIP_NAME': 'Data.zip',
    'LOCAL_ZIP': os.environ.get('FWM_LOCAL_ZIP', ''),
    # Corpus & deduplication
    'CORPUS_TYPE': 'auto',            # auto | patent | article
    'TERM_MODE': 'auto',              # auto | text | author_keywords
    'KEYWORD_MIN_COVERAGE': 0.80,
    'DEDUP_PATENT_FAMILIES': True,
    'TITLE_WEIGHT': 2,                # Title weighted 2x relative to abstract (1x)
    # Vocabulary construction (calibrated for ~15k-25k FWM patent corpus)
    'SEED': 20261218,
    'MIN_DF': 5,
    'MAX_DF_RATIO': 0.20,
    'MAX_FEATURES': 3500,
    'TOP_TERMS_PER_DOC': 14,
    'NGRAM_MAX': 3,
    'ENABLE_SAFE_CANONICALIZATION': True,
    # Co-occurrence network
    'MIN_EDGE_COOC': 3,
    'MIN_COSINE': 0.020,
    'MAX_NEIGHBORS': 30,
    # Recursive multiresolution Leiden & depth/diversity gates
    'GAMMAS': [0.3, 0.5, 0.7, 1.0, 1.3, 1.6],
    'RESTARTS': 7,
    'DEPTH_LIMIT': 4,
    'MIN_PARENT_TERMS': 20,
    'MIN_CHILD_TERMS': 6,
    'MIN_CHILD_DOCS': 15,
    'MAX_CHILDREN': 15,
    'MAX_RESIDUAL_SHARE': 0.25,
    'MAX_SINGLE_CHILD_SHARE': 0.75,
    'MIN_MODULARITY_GAIN': 0.030,
    'MIN_SEED_ARI': 0.55,
    # Composite selection weights among gate-passing candidates (sum = 1.0)
    'SCORE_W_SEED_ARI': 0.50,
    'SCORE_W_MODULARITY': 0.30,
    'SCORE_W_BALANCE': 0.20,
    # Validation, labeling & export
    'ROOT_BOOTSTRAPS': 15,
    'TOP_LABEL_TERMS': 12,
    'LABEL_TERM_COUNT': 2,
    'TOP_EXAMPLES': 8,
    'NETWORK_BACKEND': 'leiden',
    'EXPORT_RAW_CSV': False,
    'CREATE_LITE_ZIP': True,
    'DOWNLOAD_ZIP': True,
    # Exact-match exclusions only (never substrings). Preserves e.g. 'kitchen waste oil', 'food waste composting'.
    'GENERIC_TERMS': [
        'food waste', 'food wastes', 'food waste management', 'waste food',
        'kitchen waste', 'kitchen wastes', 'kitchen garbage', 'food garbage',
        'food residue', 'food residues', 'waste residue', 'waste residues',
        'organic waste', 'organic wastes', 'solid waste', 'solid wastes',
        'waste management', 'solid waste management', 'waste', 'wastes',
        'food', 'foods', 'kitchen', 'garbage', 'residue', 'residues',
        'management', 'treatment', 'disposal', 'processing', 'recycling',
        'utilization', 'recovery', 'reduction',
        'utility model', 'present invention', 'invention discloses', 'technical field',
        'prior art', 'beneficial effect', 'beneficial effects',
        'preparation method', 'manufacturing method', 'production method',
        'processing method', 'treatment method', 'treatment device', 'treatment apparatus',
        'treatment system', 'treatment equipment', 'disposal device', 'disposal apparatus',
        'processing device', 'processing apparatus', 'box body', 'device body',
        'device main', 'device main body', 'main body', 'outer shell', 'end face',
        'fixedly connected', 'movably connected', 'rotatably connected',
        'parts by weight', 'weight part', 'weight parts',
        'study', 'research', 'article', 'method', 'methods', 'system', 'systems',
        'process', 'processes', 'device', 'devices', 'apparatus', 'equipment',
        'machine', 'unit', 'units', 'mechanism', 'assembly', 'structure', 'component',
        'result', 'results', 'approach', 'invention', 'embodiment', 'embodiments',
        'application', 'preparation', 'material', 'materials', 'product', 'products',
        'raw material', 'raw materials',
    ],
}
def norm(x):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(x or ''))).strip()
import glob
docs=pd.read_csv(glob.glob("upload/D*zip")[0],dtype=str,keep_default_na=False)
docs['title']=docs.Title.map(norm)
docs['abstract']=docs.Abstract.map(norm)
TERM_MODE="text"
PATENT_AND_ACADEMIC_STOP = set('''
present invention embodiment embodiments disclosed discloses disclosing disclosure
wherein thereof thereby therein thereto therewith hereof hereby said
comprises comprising comprise comprised contains containing contain
include includes including included consists consisting consist
provided provides providing provide utilized utilizes utilizing utilize
according exemplary example examples various plurality respective respectively
first second third fourth fifth sixth seventh eighth
described describes describing relating relates relate related
paper article study studies analysis analyzed analyze aim objective objectives
findings fig figure figs patent patents claim claims
utility model belongs belonging solved solves solving solve problem problems
prior art advantage advantages beneficial effect effects
convenient simple easily easy good high low large small new novel
arranged disposed mounted connected fixed movably rotatably
upper lower inner outer left right top bottom front rear side sides
part parts portion portions body main end ends
using used use uses useful applicable suitable
characterized comprising obtain obtained obtaining
step steps following comprises manner means
jpo inpit copyright deg wt pct
'''.split())
STOP = set(ENGLISH_STOP_WORDS) | PATENT_AND_ACADEMIC_STOP

EXACT_VARIANT_MAP = {
    'bio-gas': 'biogas', 'bio-mass': 'biomass', 'bio-char': 'biochar',
    'bio-diesel': 'biodiesel', 'bio-ethanol': 'bioethanol', 'bio-fuel': 'biofuel',
    'bio-fuels': 'biofuel', 'bio-plastic': 'bioplastic', 'bio-plastics': 'bioplastic',
    'bio-fertilizer': 'biofertilizer', 'bio-fertilizers': 'biofertilizer',
    'bio-fertiliser': 'biofertilizer', 'bio-fertilisers': 'biofertilizer',
    'fertiliser': 'fertilizer', 'fertilisers': 'fertilizer',
    'bio-reactor': 'bioreactor', 'bio-reactors': 'bioreactor',
    'bio-methane': 'biomethane', 'bio-hydrogen': 'biohydrogen', 'bio-oil': 'biooil',
    'bio-energy': 'bioenergy', 'bio-degradable': 'biodegradable',
    'bio-conversion': 'bioconversion', 'bio-refinery': 'biorefinery',
    'pre-treatment': 'pretreatment', 'pre-treated': 'pretreated',
    'co-digestion': 'codigestion', 'co-composting': 'cocomposting',
    'co-fermentation': 'cofermentation', 'de-watering': 'dewatering',
    'de-odorization': 'deodorization', 'de-odorizing': 'deodorizing',
    'de-oiling': 'deoiling', 'waste-water': 'wastewater',
    'by-product': 'byproduct', 'by-products': 'byproduct',
    'shelf-life': 'shelflife', 'cold-chain': 'coldchain',
    'micro-organism': 'microorganism', 'micro-organisms': 'microorganism',
    'micro-algae': 'microalgae', 'multi-stage': 'multistage', 'two-stage': 'twostage',
    'solid-state': 'solidstate', 'liquid-solid': 'solidliquid', 'solid-liquid': 'solidliquid',
    'oil-water': 'oilwater', 'water-oil': 'oilwater', 'zero-waste': 'zerowaste',
    'valorisation': 'valorization', 'hydrolysate': 'hydrolyzate', 'hydrolysates': 'hydrolyzate',
    'odour': 'odor', 'odours': 'odor', 'mould': 'mold', 'moulds': 'mold',
    'fibre': 'fiber', 'fibres': 'fiber', 'flavour': 'flavor', 'flavours': 'flavor',
    'colour': 'color', 'colours': 'color', 'deodorisation': 'deodorization',
    'pasteurisation': 'pasteurization', 'sterilisation': 'sterilization',
    'carbonisation': 'carbonization', 'pyrolytic': 'pyrolysis',
    'composters': 'composter', 'digesters': 'digester', 'digestors': 'digester',
    'digestor': 'digester', 'fermenters': 'fermenter', 'fermentors': 'fermenter', 'fermentor': 'fermenter',
}

SINGULAR_EXCEPTIONS = {
    'gas', 'biogas', 'syngas', 'biomass', 'glass', 'grass', 'brass', 'mass', 'molasses',
    'process', 'excess', 'access', 'press', 'stress', 'loss', 'cross', 'phosphorus',
    'humus', 'citrus', 'fungus', 'bacillus', 'lactobacillus', 'aspergillus',
    'streptococcus', 'pseudomonas', 'trichoderma', 'saccharomyces', 'rhizopus', 'mucor',
    'virus', 'genus', 'status', 'focus', 'radius', 'apparatus', 'analysis',
    'hydrolysis', 'pyrolysis', 'electrolysis', 'catalysis', 'photolysis', 'synthesis',
    'biosynthesis', 'osmosis', 'dialysis', 'acidogenesis', 'methanogenesis',
    'acetogenesis', 'thermogenesis', 'compost', 'yeast', 'crust', 'dust', 'exhaust',
    'basis', 'axis', 'species', 'series', 'feces', 'faeces', 'lees', 'dregs', 'husks',
    'debris', 'lens', 'chitosan', 'pectin', 'lignin', 'protein', 'vitamin', 'starch',
    'sludge', 'leachate', 'composting', 'methane', 'ethanol', 'biodiesel', 'biochar',
    'larvae', 'algae', 'microalgae', 'bacteria', 'fungi', 'media', 'data', 'strata', 'ammonia', 'urea',
}

CANONICAL_LOG = {}
def canonicalize_token(token):
    if not CFG['ENABLE_SAFE_CANONICALIZATION']:
        return token
    orig = token
    if token in EXACT_VARIANT_MAP:
        token = EXACT_VARIANT_MAP[token]
    elif '-' in token and token.replace('-', '') in EXACT_VARIANT_MAP:
        token = EXACT_VARIANT_MAP[token.replace('-', '')]
    if len(token) >= 4 and token not in SINGULAR_EXCEPTIONS and token.endswith('s'):
        if token.endswith('ies') and len(token) >= 5 and token[-4] not in 'aeiou':
            token = token[:-3] + 'y'
        elif token.endswith(('ches', 'shes', 'xes', 'zes')) and len(token) >= 5:
            token = token[:-2]
        elif not token.endswith(('ss', 'us', 'is', 'as', 'os', 'es')):
            token = token[:-1]
        elif token.endswith('es') and len(token) >= 5 and token[-3] in 'bdgklmnprtvz':
            if not token.endswith(('ses', 'ces')):
                token = token[:-1]
    if token != orig:
        CANONICAL_LOG[orig] = token
    return token

def clean_patent_boilerplate(text):
    if not text:
        return ''
    s = re.sub(r'\bJPO\s*&\s*INPIT\b', ' ', text, flags=re.I)
    return re.sub(r'COPYRIGHT\s*\(C\)\s*\d{4}[^.]*', ' ', s, flags=re.I)

GENERIC = {norm(t).casefold() for t in CFG['GENERIC_TERMS']}
TOKEN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*|[^\s]", re.UNICODE)
VALID_WORD = re.compile(r"[a-z][a-z0-9]*(?:[-'][a-z0-9]+)*")

def literal_terms(text):
    out, chunk = [], []
    def flush():
        n_c = len(chunk)
        for k in range(1, CFG['NGRAM_MAX'] + 1):
            for i in range(n_c - k + 1):
                t = ' '.join(chunk[i:i+k])
                if t not in GENERIC:
                    out.append(t)
        chunk.clear()
    for match in TOKEN.finditer(clean_patent_boilerplate(text).casefold()):
        raw_tok = match.group()
        if len(raw_tok) < 2 or not VALID_WORD.fullmatch(raw_tok):
            flush()
            continue
        tok = canonicalize_token(raw_tok)
        if len(tok) < 2 or tok in STOP:
            flush()
        else:
            chunk.append(tok)
    flush()
    return out

def author_terms(text):
    sep = r'[;|\n]+' if re.search(r'[;|\n]', text) else r',+'
    return [t for x in re.split(sep, text) if len(t := norm(x).casefold().strip(' .')) >= 2 and t not in GENERIC]

if TERM_MODE == 'text':
    texts = (((docs.title + '. ') * int(CFG['TITLE_WEIGHT'])) + docs.abstract).tolist()
    anal = literal_terms
else:
    texts = docs.keywords.tolist()
    anal = author_terms

vec = TfidfVectorizer(
    vocabulary=pd.read_csv('tables/term_vocabulary.csv',keep_default_na=False).term.tolist(),
    analyzer=anal, min_df=CFG['MIN_DF'], max_df=CFG['MAX_DF_RATIO'],
    max_features=CFG['MAX_FEATURES'], sublinear_tf=True, dtype=np.float32
)
X = vec.fit_transform(texts).tocsr()
vocab = np.array(vec.get_feature_names_out())
rr, cc = [], []
top_k_doc = int(CFG['TOP_TERMS_PER_DOC'])
for i in range(X.shape[0]):
    lo, hi = X.indptr[i], X.indptr[i + 1]
    if lo == hi:
        continue
    idx, weights = X.indices[lo:hi], X.data[lo:hi]
    if TERM_MODE == 'text' and len(idx) > top_k_doc:
        chosen = idx[np.lexsort((idx, -weights))[:top_k_doc]].tolist()
    else:
        chosen = idx.tolist()
    rr.extend([i] * len(chosen))
    cc.extend(chosen)

B = sparse.csr_matrix((np.ones(len(rr), dtype=np.int32), (rr, cc)), shape=X.shape, dtype=np.int32)
keep = np.asarray(B.sum(axis=0)).ravel() > 0
B, X, vocab = B[:, keep].tocsr(), X[:, keep].tocsr(), vocab[keep]
freq = np.asarray(B.sum(axis=0)).ravel().astype(int)
V=pd.read_csv('tables/term_vocabulary.csv')
print(len(vocab),sum(V.term.values!=vocab),sum(freq!=V.document_frequency))
pd.DataFrame(dict(term=vocab,f=freq)).to_csv('rebuilt.csv',index=False)
sparse.save_npz('B.npz',B)
