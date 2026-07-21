import multiprocessing
multiprocessing.freeze_support()

import os
import re
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns

from gensim import corpora
from gensim.models import LdaModel, TfidfModel
from gensim.models.coherencemodel import CoherenceModel
from gensim.models.phrases import Phrases, Phraser

import spacy
from spacy.matcher import Matcher
from spacy.util import filter_spans
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

from scipy.spatial.distance import jensenshannon
from sklearn.metrics.pairwise import cosine_similarity

import pyLDAvis.gensim_models as gensimvis
import pyLDAvis

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# -------------------------
# Configurable settings (final)
# -------------------------
DATA_PATH = os.path.join(r"C:\Aarabhi\PYTHON\TEXT ANALYTICS\10_MAY\scopus_540.csv")
PASSES_SWEEP = 8
ITERATIONS_SWEEP = 150
PASSES = 80
ITERATIONS = 1200
RANDOM_STATE = 42
TOPN_TERMS = 12
REPRESENTATIVE_DOC_CUTOFF = 10
NGRAM_MIN_COUNT = 2
BIGRAM_THRESHOLD = 6
TRIGRAM_THRESHOLD = 6
MIN_DOC_FREQ = 5
MAX_DOC_PROP = 0.45
REMOVE_TOP_N_DOMAIN_TOKENS = 25
USE_TFIDF_FOR_LDA = False
ENABLE_TRIGRAMS = True
CHUNKSIZE = 4000
UPDATE_EVERY = 0

ALPHA_GRID = ['asymmetric', 0.01]
ETA_GRID = ['auto', 0.001]
FINAL_ALPHA = 0.01
FINAL_ETA = 0.001

CUSTOM_STOPWORDS = {
    "area","change","data","model","models","result","results","method","methods","analysis",
    "study","paper","approach","based","using","use","research","found","show","effect",
    "map","region","value","indicator","identification","factor"
}

CANONICAL_MAP = {
    "soc":"soc",
    "ldn":"land_degradation_neutrality",
    "soil_organic_carbon":"soil_organic_carbon",
    "machine-learning":"machine_learning",
    "machine_lrn":"machine_learning",
    "machine-lrn":"machine_learning",
    "remote-sensing":"remote_sensing",
    "land_cove":"land_cover",
    "landcove":"land_cover",
    "erosi":"erosion","eros":"erosion",
    "fores":"forest","forestt":"forest",
    "managem":"management","manag":"management",
    "soil":"soil","erosion":"erosion","soil_erosion":"soil_erosion",
    "soil_loss":"soil_loss","soilloss":"soil_loss",
    "universal_soil_loss_equation":"universal_soil_loss_equation","usle":"universal_soil_loss_equation",
    "land_management":"land_management","land_managements":"land_management"
}

RE_ARTIFACTS = [
    (re.compile(r'elsevi[_\-\s]*right', flags=re.I), ' '),
    (re.compile(r'elsevier|elsvier', flags=re.I), ' '),
    (re.compile(r'copyright|rights?\s+reserved', flags=re.I), ' '),
    (re.compile(r'fig\.\s*\d+|figure\s*\d+', flags=re.I), ' '),
    (re.compile(r'©|\u00A9', flags=re.I), ' '),
]
RE_DOI = re.compile(r'http\S+|doi:\S+|\bdoi\b\S*', flags=re.I)
RE_NONALNUM = re.compile(r'[^A-Za-z0-9_\s-]')
RE_WS = re.compile(r'\s+')

# Co-occurrence merges (apply after phraseification, before dictionary)
CO_OCCUR_MERGES = [
    ("soil", "erosion", "soil_erosion"),
    ("land", "cover", "land_cover"),
    ("soil", "loss", "soil_loss"),
    ("soil", "water", "soil_water"),
    ("climate", "driven", "climate_driven"),
    ("machine", "learning", "machine_learning"),
    ("remote", "sensing", "remote_sensing"),
    ("universal", "soil_loss_equation", "universal_soil_loss_equation"),
]

def merge_cooccurring(doc_tokens):
    s = set(doc_tokens)
    out = doc_tokens.copy()
    for a, b, merged in CO_OCCUR_MERGES:
        if a in s and b in s:
            # remove all occurrences of a and b then append merged token once
            out = [t for t in out if t != a and t != b]
            out.append(merged)
    return out

# -------------------------
# Helpers
# -------------------------
def clean_text(text: str) -> str:
    text = str(text)
    for pat, repl in RE_ARTIFACTS:
        text = pat.sub(repl, text)
    text = RE_DOI.sub(" ", text)
    text = RE_NONALNUM.sub(" ", text)
    text = RE_WS.sub(" ", text).lower().strip()
    return text

def normalize_weird_lemmas(tok: str) -> str:
    if tok == "datum":
        return "data"
    if tok in {"sustainable-development","sustainable_development"}:
        return "sustainable"
    return tok

def fix_truncated_tokens(tok: str) -> str:
    if tok in CANONICAL_MAP:
        return CANONICAL_MAP[tok]
    if tok.endswith("erosi") or tok == "erosi":
        return "erosion"
    if tok.endswith("managem") or tok == "manag":
        return "management"
    return tok

# spaCy matcher patterns to force merges for domain phrases
matcher = Matcher(nlp.vocab)
matcher.add("SOIL_EROSION", [[{"LEMMA":"soil"}, {"LEMMA":"erosion"}]])
matcher.add("SOIL_LOSS", [[{"LEMMA":"soil"}, {"LEMMA":"loss"}]])
matcher.add("UNIVERSAL_SOIL_LOSS_EQUATION", [[{"LEMMA":"universal"}, {"LEMMA":"soil"}, {"LEMMA":"loss"}, {"LEMMA":"equation"}]])
matcher.add("SOIL_ORGANIC_CARBON", [[{"LEMMA":"soil"},{"LEMMA":"organic"},{"LEMMA":"carbon"}]])
matcher.add("WIND_EROSION", [[{"LEMMA":"wind"},{"LEMMA":"erosion"}]])
matcher.add("SOIL_WATER", [[{"LEMMA":"soil"},{"LEMMA":"water"}]])
matcher.add("LAND_COVER", [[{"LEMMA":"land"},{"LEMMA":"cover"}]])
matcher.add("LAND_MANAGEMENT", [[{"LEMMA":"land"},{"LEMMA":"management"}]])
matcher.add("MACHINE_LEARNING", [[{"LEMMA":"machine"},{"LEMMA":"learning"}]])
matcher.add("REMOTE_SENSING", [[{"LEMMA":"remote"},{"LEMMA":"sensing"}]])
matcher.add("LAND_DEGRADATION_NEUTRALITY", [[{"LEMMA":"land"},{"LEMMA":"degradation"},{"LEMMA":"neutrality"}]])
matcher.add("CLIMATE_DRIVEN", [[{"LEMMA":"climate"},{"LEMMA":"driven"}]])

def merge_matches_and_extract(text: str):
    """
    Use non-overlapping spans (filter_spans) to avoid E102 retokenizer errors.
    Merge longest spans first and then extract canonicalized lemmas.
    """
    doc = nlp(text)
    matches = matcher(doc)
    if matches:
        # build Span objects for all matches
        spans = [doc[start:end] for match_id, start, end in matches]
        # filter_spans removes overlaps, keeping the longest spans
        spans = filter_spans(spans)
        if spans:
            try:
                with doc.retokenize() as retokenizer:
                    for span in spans:
                        merged_lemma = "_".join([t.lemma_.lower() for t in span])
                        retokenizer.merge(span, attrs={"LEMMA": merged_lemma})
            except Exception as e:
                logging.warning("Retokenizer merge warning: %s", e)
    toks = [
        normalize_weird_lemmas(fix_truncated_tokens(t.lemma_.lower()))
        for t in doc
        if not t.is_stop and t.pos_ in {"NOUN","ADJ","PROPN"} and len(t.lemma_)>2
    ]
    return toks

def apply_canonical_map(tokens):
    token_set = set(tokens)
    out = []
    for t in tokens:
        t2 = CANONICAL_MAP.get(t, t)
        if t2 == "machine" and "learning" in token_set:
            out.append("machine_learning"); continue
        if t2 == "remote" and "sensing" in token_set:
            out.append("remote_sensing"); continue
        if t2 in CUSTOM_STOPWORDS:
            continue
        out.append(t2)
    return out

# -------------------------
# Main pipeline
# -------------------------
def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, header=0)
    for col in ("title","abstract"):
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
    df["title"] = df["title"].fillna("").astype(str)
    df["abstract"] = df["abstract"].fillna("").astype(str)
    if "keywords_author" in df.columns:
        df["keywords"] = df["keywords_author"].fillna("").astype(str)
    else:
        df["keywords"] = ""
    df["text"] = (df["title"] + " " + df["abstract"] + " " + df["keywords"]).str.strip()
    logging.info("Loaded %d documents", len(df))

    for w in CUSTOM_STOPWORDS:
        nlp.vocab[w].is_stop = True

    tokenized_initial = []
    for txt in tqdm(df["text"].astype(str), desc="Initial tokenization"):
        cleaned = clean_text(txt)
        toks = merge_matches_and_extract(cleaned)
        toks = apply_canonical_map(toks)
        # DEDUP REMOVED (preserve within-document token frequency)
        tokenized_initial.append(toks)

    if len(tokenized_initial) == 0:
        raise ValueError("No tokens after initial pass")

    bigram = Phrases(tokenized_initial, min_count=NGRAM_MIN_COUNT, threshold=BIGRAM_THRESHOLD)
    bigram_mod = Phraser(bigram)
    tokenized_bi = [bigram_mod[doc] for doc in tokenized_initial]
    if ENABLE_TRIGRAMS:
        trigram = Phrases(tokenized_bi, min_count=NGRAM_MIN_COUNT, threshold=TRIGRAM_THRESHOLD)
        trigram_mod = Phraser(trigram)
        tokenized_phrased = [trigram_mod[bigram_mod[doc]] for doc in tokenized_initial]
    else:
        tokenized_phrased = tokenized_bi

    dictionary = corpora.Dictionary(tokenized_phrased)
    dictionary.filter_extremes(no_below=2, no_above=0.98, keep_n=25000)
    term_dfs = dictionary.dfs
    freq_sorted = sorted(term_dfs.items(), key=lambda x: x[1], reverse=True)
    top_tokens = [dictionary[id] for id, _ in freq_sorted[:REMOVE_TOP_N_DOMAIN_TOKENS]]
    logging.info("Top frequent tokens (inspect): %s", ", ".join(top_tokens[:30]))

    tokenized = []
    for txt in tqdm(df["text"].astype(str), desc="Re-tokenize final"):
        cleaned = clean_text(txt)
        toks = merge_matches_and_extract(cleaned)
        toks = apply_canonical_map(toks)
        tokenized.append(toks)
    tokenized_bi = [bigram_mod[doc] for doc in tokenized]
    if ENABLE_TRIGRAMS:
        tokenized_final = [trigram_mod[doc] for doc in tokenized_bi]
    else:
        tokenized_final = tokenized_bi

    # --- Apply co-occurrence merges before building dictionary ---
    tokenized_final = [merge_cooccurring(doc) for doc in tokenized_final]

    dictionary = corpora.Dictionary(tokenized_final)
    dictionary.filter_extremes(no_below=MIN_DOC_FREQ, no_above=MAX_DOC_PROP, keep_n=12000)
    dictionary.compactify()
    corpus_bow = [dictionary.doc2bow(doc) for doc in tokenized_final]
    logging.info("Final dictionary size: %d", len(dictionary))
    logging.info("If terms still split topics, add them to CANONICAL_MAP or matcher patterns and re-run.")

    corpus_for_lda = list(TfidfModel(corpus_bow, normalize=True)[corpus_bow]) if USE_TFIDF_FOR_LDA else corpus_bow

    coherence_scores = []
    models = {}

    def compute_doc_topic_probs(model, corpus):
        arr = []
        for bow in corpus:
            dist = model.get_document_topics(bow, minimum_probability=0)
            arr.append(np.array([p for _, p in sorted(dist, key=lambda x: x[0])]))
        return np.vstack(arr)

    for K in range(3, 16):
        logging.info("Sweep K=%d (quick)", K)
        model = LdaModel(
            corpus=corpus_for_lda, id2word=dictionary, num_topics=K,
            random_state=RANDOM_STATE, passes=PASSES_SWEEP, iterations=ITERATIONS_SWEEP,
            alpha='asymmetric', eta='auto', eval_every=None, minimum_probability=0.0,
            update_every=UPDATE_EVERY, chunksize=CHUNKSIZE
        )
        cm = CoherenceModel(model=model, texts=tokenized_final, dictionary=dictionary, coherence='c_v', processes=1)
        cv = cm.get_coherence()
        coherence_scores.append((K, cv))
        models[K] = model
        logging.info("K=%d C_V=%.4f", K, cv)

    coherence_df = pd.DataFrame(coherence_scores, columns=["K", "coherence_c_v"]).sort_values("K")
    coherence_df.to_csv("coherence_sweep_final.csv", index=False)

    # --- Automatically select K with the highest coherence score (no fixed K) ---
    chosen_k, chosen_cv = max(coherence_scores, key=lambda x: x[1])
    logging.info("Coherence scores by K:\n%s", coherence_df.to_string(index=False))
    logging.info("Highest coherence K=%d (C_V=%.4f) -> selected as chosen_k", chosen_k, chosen_cv)

    best_cv = -1.0
    best_combo = None
    for alpha in ALPHA_GRID:
        for eta in ETA_GRID:
            logging.info("Tuning alpha=%s eta=%s", alpha, eta)
            model = LdaModel(
                corpus=corpus_for_lda, id2word=dictionary, num_topics=chosen_k,
                random_state=RANDOM_STATE, passes=PASSES, iterations=ITERATIONS,
                alpha=alpha, eta=eta, eval_every=None, minimum_probability=0.0,
                update_every=UPDATE_EVERY, chunksize=CHUNKSIZE
            )
            cm = CoherenceModel(model=model, texts=tokenized_final, dictionary=dictionary, coherence='c_v', processes=1)
            cv = cm.get_coherence()
            logging.info("alpha=%s eta=%s => C_V=%.4f", alpha, eta, cv)
            if cv > best_cv:
                best_cv = cv
                best_combo = (alpha, eta)

    final_alpha = FINAL_ALPHA if FINAL_ALPHA is not None else (best_combo[0] if best_combo else 'asymmetric')
    final_eta = FINAL_ETA if FINAL_ETA is not None else (best_combo[1] if best_combo else 'auto')

    final_model = LdaModel(
        corpus=corpus_for_lda, id2word=dictionary, num_topics=chosen_k,
        random_state=RANDOM_STATE, passes=PASSES, iterations=ITERATIONS,
        alpha=final_alpha, eta=final_eta, eval_every=None, minimum_probability=0.0,
        update_every=UPDATE_EVERY, chunksize=CHUNKSIZE
    )
    final_cm = CoherenceModel(model=final_model, texts=tokenized_final, dictionary=dictionary, coherence='c_v', processes=1)
    final_cv = final_cm.get_coherence()
    logging.info("Final model K=%d alpha=%s eta=%s C_V=%.4f", chosen_k, str(final_alpha), str(final_eta), final_cv)

    topics = []
    for t in range(chosen_k):
        terms = final_model.show_topic(t, topn=TOPN_TERMS)
        topics.append((t, [w for w, _ in terms]))
        logging.info("Topic %d: %s", t, " ".join([w for w, _ in terms]))

    doc_topic_probs = compute_doc_topic_probs(final_model, corpus_for_lda)
    df["top_topic"] = doc_topic_probs.argmax(axis=1)
    df["top_topic_prob"] = doc_topic_probs.max(axis=1)

    rows_out = []
    for t, token_list in topics:
        cm_t = CoherenceModel(topics=[token_list], texts=tokenized_final, dictionary=dictionary, coherence='c_v', processes=1)
        rows_out.append({
            "topic_id": t,
            "top_terms": ", ".join(token_list),
            "coherence_c_v": cm_t.get_coherence(),
            "doc_count_top_topic": int((df["top_topic"] == t).sum())
        })
    pd.DataFrame(rows_out).sort_values("topic_id").to_csv(f"final_lda_k{chosen_k}_topics_final.csv", index=False)

    # quick token frequency check to verify merged tokens
    flat = [t for doc in tokenized_final for t in doc]
    token_counts = Counter(flat).most_common(80)
    pd.DataFrame(token_counts, columns=["token", "count"]).to_csv("token_counts_final.csv", index=False)

    # save doc-topic matrix
    doc_topic_df = pd.DataFrame(doc_topic_probs, columns=[f"topic_{i}" for i in range(chosen_k)])
    if "id" in df.columns:
        doc_topic_df["id"] = df["id"].values
    doc_topic_df.to_csv(f"final_doc_topic_matrix_k{chosen_k}_final.csv", index=False)

    # topic-word probability matrix and similarity heatmaps
    vocab_size = len(dictionary)
    topic_word_probs = np.zeros((chosen_k, vocab_size))
    for t in range(chosen_k):
        for word_id, prob in final_model.get_topic_terms(t, topn=vocab_size):
            topic_word_probs[t, word_id] = prob
    topic_word_probs /= (topic_word_probs.sum(axis=1, keepdims=True) + 1e-12)

    jsd_mat = np.zeros((chosen_k, chosen_k))
    for i in range(chosen_k):
        for j in range(chosen_k):
            jsd_mat[i, j] = jensenshannon(topic_word_probs[i], topic_word_probs[j])
    max_jsd = jsd_mat.max() if jsd_mat.max() > 0 else 1.0
    jsd_sim = 1 - (jsd_mat / max_jsd)

    try:
        from sentence_transformers import SentenceTransformer
        sbert = SentenceTransformer("all-MiniLM-L6-v2")
        id2token = {i: w for w, i in dictionary.token2id.items()}
        vocab = [id2token[i] for i in range(len(id2token))]
        token_embs = sbert.encode(vocab, show_progress_bar=False)
        topic_emb = np.zeros((chosen_k, token_embs.shape[1]))
        for t in range(chosen_k):
            probs = topic_word_probs[t]
            topic_emb[t] = (probs @ token_embs) / (probs.sum() + 1e-12)
        cos_sim = cosine_similarity(topic_emb)
    except Exception:
        cos_sim = cosine_similarity(topic_word_probs)

    plt.figure(figsize=(8,6))
    sns.heatmap(jsd_sim, annot=True, fmt=".2f", cmap="viridis", xticklabels=[f"T{t}" for t in range(chosen_k)], yticklabels=[f"T{t}" for t in range(chosen_k)])
    plt.title(f"Topic similarity (1 - normalized JSD) - K={chosen_k}")
    plt.tight_layout(); plt.savefig(f"final_topic_jsd_similarity_k{chosen_k}_final.png", dpi=300); plt.close()

    plt.figure(figsize=(8,6))
    sns.heatmap(cos_sim, annot=True, fmt=".2f", cmap="magma", xticklabels=[f"T{t}" for t in range(chosen_k)], yticklabels=[f"T{t}" for t in range(chosen_k)])
    plt.title(f"Topic similarity (cosine on topic embeddings) - K={chosen_k}")
    plt.tight_layout(); plt.savefig(f"final_topic_cosine_similarity_k{chosen_k}_final.png", dpi=300); plt.close()

    try:
        vis = gensimvis.prepare(final_model, corpus_for_lda, dictionary)
        pyLDAvis.save_html(vis, f"final_lda_k{chosen_k}_pyldavis_final.html")
    except Exception as e:
        logging.warning("pyLDAvis export failed: %s", e)

    logging.info("Done. Final K=%d (highest coherence) final_CV=%.4f", chosen_k, final_cv)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()