#!/usr/bin/env python3
"""
Assignment 4 - Anaphora Resolution on the GAP dataset
=====================================================

Covers every part of the assignment:

  Problem 1  candidate NP extraction with a standard POS tagger (Stanza, PTB tags)
  Problem 2  random antecedent baseline (average over 100 runs)
  Problem 3  most-recent-antecedent baseline
  Problem 4  Logistic Regression written from scratch (numpy), tuned on dev, tested on test
  Problem 5  all features + learned weights, top-5 with an interpretation
  Problem 6  error analysis (categorised errors + examples)
  Problem 7  rule-based Hobbs' algorithm on Stanza constituency (CFG) parses
  Problem 8  LR vs Hobbs comparison (quantitative + qualitative)
  Extra      the same LR pipeline with scikit-learn  (--backend sklearn / both)

Evaluation protocol (identical for every method, so the numbers are comparable)
-------------------------------------------------------------------------------
* A candidate NP is *positive* if it overlaps (by characters) a GAP mention A/B whose
  coref label is TRUE.  Every method outputs at most ONE candidate per pronoun.
* precision = correct / #pronouns for which a prediction was made
  recall    = correct / #gold antecedents (examples whose answer is A or B)
  F-score   = harmonic mean
  acc_all        = (correct + correctly-abstained "Neither" cases) / all examples
  acc_resolvable = correct / examples that have a gold antecedent
  Random / most-recent / Hobbs always answer when they can, so they cannot get
  "Neither" cases right; the LR model can abstain when its best score < threshold.
"""
import argparse
import csv
import json
import os
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque, namedtuple

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

sys.setrecursionlimit(20000)

S_LABELS = {"S", "SINV", "SQ"}
Tok = namedtuple("Tok", "text tag cs ce sent")

# --------------------------------------------------------------------------------------
# Lexicons (gender / person-ness)
# --------------------------------------------------------------------------------------
MALE_WORDS = {
    "mr", "mister", "sir", "lord", "king", "prince", "duke", "earl", "baron", "count", "emperor",
    "father", "dad", "brother", "son", "husband", "boyfriend", "man", "boy", "gentleman", "actor",
    "waiter", "nephew", "uncle", "grandfather", "grandson", "stepfather", "stepson", "groom",
    "bachelor", "monk", "priest", "godfather", "businessman", "chairman", "policeman", "fireman",
}
FEMALE_WORDS = {
    "mrs", "ms", "miss", "madam", "madame", "lady", "queen", "princess", "duchess", "countess",
    "empress", "mother", "mom", "mum", "sister", "daughter", "wife", "girlfriend", "woman", "girl",
    "actress", "waitress", "niece", "aunt", "grandmother", "granddaughter", "stepmother",
    "stepdaughter", "bride", "nun", "heroine", "widow", "mistress", "godmother", "businesswoman",
    "chairwoman", "policewoman",
}
TITLE_MALE = {"mr", "mister", "sir", "lord", "king", "prince", "duke", "earl", "baron", "emperor"}
TITLE_FEMALE = {"mrs", "ms", "miss", "madam", "madame", "lady", "queen", "princess", "duchess",
                "countess", "empress"}
PERSON_NOUNS = {
    "player", "member", "singer", "author", "writer", "artist", "director", "coach", "president",
    "minister", "politician", "candidate", "student", "teacher", "professor", "doctor", "captain",
    "manager", "leader", "officer", "judge", "lawyer", "owner", "founder", "poet", "composer",
    "producer", "editor", "journalist", "reporter", "athlete", "champion", "winner", "governor",
    "senator", "mayor", "chief", "pastor", "scientist", "engineer", "soldier", "general",
    "commander", "secretary", "child", "friend", "colleague", "partner", "mentor", "pupil",
    "dancer", "musician", "guitarist", "drummer", "pianist", "actor", "actress", "bishop",
    "cardinal", "chancellor", "ambassador", "wrestler", "boxer", "swimmer", "runner", "driver",
    "biographer", "novelist", "painter", "sculptor", "architect", "executive", "chairman",
}
MALE_NAMES = set(['james', 'john', 'robert', 'michael', 'william', 'david', 'richard', 'joseph', 'thomas', 'charles', 'christopher', 'daniel', 'matthew', 'anthony', 'mark', 'donald', 'steven', 'paul', 'andrew', 'joshua', 'kenneth', 'kevin', 'brian', 'george', 'edward', 'ronald', 'timothy', 'jason', 'jeffrey', 'ryan', 'jacob', 'gary', 'nicholas', 'eric', 'jonathan', 'stephen', 'larry', 'justin', 'scott', 'brandon', 'benjamin', 'samuel', 'gregory', 'frank', 'alexander', 'raymond', 'patrick', 'jack', 'dennis', 'jerry', 'tyler', 'aaron', 'jose', 'henry', 'adam', 'douglas', 'nathan', 'peter', 'zachary', 'kyle', 'walter', 'harold', 'jeremy', 'ethan', 'carl', 'keith', 'roger', 'gerald', 'christian', 'terry', 'sean', 'arthur', 'austin', 'noah', 'lawrence', 'jesse', 'joe', 'bryan', 'billy', 'bruce', 'albert', 'willie', 'gabriel', 'logan', 'alan', 'juan', 'wayne', 'roy', 'ralph', 'randy', 'eugene', 'vincent', 'russell', 'elijah', 'louis', 'bobby', 'philip', 'johnny', 'tom', 'jim', 'bob', 'bill', 'mike', 'dave', 'steve', 'tony', 'andy', 'rick', 'fred', 'ben', 'sam', 'max', 'leo', 'oscar', 'hugo', 'felix', 'victor', 'simon', 'martin', 'francis', 'alfred', 'ernest', 'herbert', 'howard', 'leonard', 'norman', 'stanley', 'lewis', 'oliver', 'harry', 'jimmy', 'tommy', 'charlie', 'freddie', 'rupert', 'sebastian', 'maxwell', 'clarence', 'cecil', 'reginald', 'leslie', 'percy', 'lionel', 'nigel', 'colin', 'ian', 'neil', 'alistair', 'duncan', 'angus', 'hamish', 'ewan', 'rodney', 'gordon', 'graham', 'malcolm', 'trevor', 'derek', 'barry', 'kenny', 'ronnie', 'rafael', 'carlos', 'miguel', 'luis', 'pedro', 'pablo', 'antonio', 'diego', 'fernando', 'ricardo', 'alejandro', 'mohammed', 'ahmed', 'ali', 'omar', 'hassan', 'ibrahim', 'yusuf', 'rahul', 'amit', 'raj', 'vijay', 'sanjay', 'anil', 'ravi', 'arjun', 'kumar', 'hans', 'karl', 'otto', 'klaus', 'wolfgang', 'friedrich', 'heinrich', 'johann', 'ludwig', 'giovanni', 'marco', 'luca', 'paolo', 'mario', 'enrique', 'jean', 'pierre', 'jacques', 'louis', 'michel', 'andre', 'philippe', 'laurent', 'alain', 'vladimir', 'ivan', 'sergei', 'dmitri', 'boris', 'nikolai', 'alexei', 'yuri'])
FEMALE_NAMES = set(['mary', 'patricia', 'jennifer', 'linda', 'elizabeth', 'barbara', 'susan', 'jessica', 'sarah', 'karen', 'nancy', 'lisa', 'betty', 'margaret', 'sandra', 'ashley', 'kimberly', 'emily', 'donna', 'michelle', 'dorothy', 'carol', 'amanda', 'melissa', 'deborah', 'stephanie', 'rebecca', 'sharon', 'laura', 'cynthia', 'kathleen', 'amy', 'shirley', 'angela', 'helen', 'anna', 'brenda', 'pamela', 'nicole', 'emma', 'samantha', 'katherine', 'christine', 'debra', 'rachel', 'catherine', 'carolyn', 'janet', 'ruth', 'maria', 'heather', 'diane', 'virginia', 'julie', 'joyce', 'victoria', 'olivia', 'kelly', 'christina', 'lauren', 'joan', 'evelyn', 'judith', 'megan', 'cheryl', 'andrea', 'hannah', 'martha', 'jacqueline', 'frances', 'gloria', 'ann', 'teresa', 'kathryn', 'sara', 'janice', 'jean', 'alice', 'madison', 'doris', 'abigail', 'julia', 'judy', 'grace', 'denise', 'amber', 'marilyn', 'beverly', 'danielle', 'theresa', 'sophia', 'marie', 'diana', 'brittany', 'natalie', 'isabella', 'charlotte', 'rose', 'alexis', 'kayla', 'jane', 'eleanor', 'edith', 'florence', 'gladys', 'mildred', 'agnes', 'ethel', 'irene', 'hazel', 'lillian', 'louise', 'lucy', 'matilda', 'harriet', 'josephine', 'mabel', 'beatrice', 'cecilia', 'clara', 'constance', 'dolores', 'eliza', 'eva', 'fiona', 'flora', 'georgia', 'gillian', 'hilda', 'iris', 'ivy', 'jenny', 'jill', 'joanna', 'kate', 'katie', 'kim', 'lorraine', 'lydia', 'mabel', 'maggie', 'marcia', 'marian', 'marjorie', 'molly', 'nora', 'paula', 'penny', 'phyllis', 'rita', 'rosa', 'sally', 'sylvia', 'tina', 'tracy', 'valerie', 'vera', 'violet', 'wendy', 'yvonne', 'zoe', 'nina', 'sofia', 'isabel', 'carmen', 'lucia', 'elena', 'camila', 'valentina', 'gabriela', 'fatima', 'aisha', 'priya', 'anjali', 'sunita', 'kavita', 'neha', 'pooja', 'sita', 'gita', 'lakshmi', 'ingrid', 'greta', 'heidi', 'petra', 'ursula', 'brigitte', 'monika', 'giulia', 'francesca', 'chiara', 'claudia', 'sophie', 'camille', 'amelie', 'natasha', 'olga', 'svetlana', 'tatiana', 'irina', 'katya'])


def _add_nltk_names():
    """Use the NLTK names corpus when it is already installed (never downloads anything)."""
    try:
        from nltk.corpus import names
        m = {w.lower() for w in names.words("male.txt")}
        f = {w.lower() for w in names.words("female.txt")}
    except Exception:
        return 0
    MALE_NAMES.update(m - f)
    FEMALE_NAMES.update(f - m)
    amb = MALE_NAMES & FEMALE_NAMES
    MALE_NAMES.difference_update(amb)
    FEMALE_NAMES.difference_update(amb)
    return len(m) + len(f)


_NLTK_OK = _add_nltk_names()


def _gender_counts(exs):
    """token -> [male, female] counts from gold antecedents of he/she/his/her pronouns."""
    counts = defaultdict(lambda: [0, 0])
    for ex in exs:
        if ex.pron_gender is None:
            continue
        for (_, g0, g1, is_true) in ex.gold:
            if not is_true:
                continue
            for t in ex.toks:
                if t.cs >= g0 and t.ce <= g1 and t.tag.startswith("NNP"):
                    counts[t.text.lower()][0 if ex.pron_gender == "M" else 1] += 1
    return counts


def _lexicon(counts, min_purity=0.75):
    lex = {}
    for w, (m, f) in counts.items():
        if m / (m + f) >= min_purity:
            lex[w] = "M"
        elif f / (m + f) >= min_purity:
            lex[w] = "F"
    return lex


def assign_lexicons(train, dev, test, folds=5, enabled=True):
    """Name->gender lexicon learned from TRAINING gold labels only.
    Cross-fitted: a training passage only sees names learned from the OTHER folds, so training
    features have the same 'unknown name' rate as dev/test (otherwise the model learns that
    gold antecedents always have a known gender and fails on unseen names)."""
    for ex in train + dev + test:
        ex.lex = {}
    if not enabled:
        return
    per_fold = [defaultdict(lambda: [0, 0]) for _ in range(folds)]
    total = defaultdict(lambda: [0, 0])
    for k in range(folds):
        part = [ex for i, ex in enumerate(train) if i % folds == k]
        for w, (m, f) in _gender_counts(part).items():
            per_fold[k][w] = [m, f]
            total[w][0] += m
            total[w][1] += f
    for k in range(folds):
        rest = defaultdict(lambda: [0, 0])
        for w, (m, f) in total.items():
            pm, pf = per_fold[k].get(w, [0, 0])
            if m - pm + f - pf > 0:
                rest[w] = [m - pm, f - pf]
        lex = _lexicon(rest)
        for i, ex in enumerate(train):
            if i % folds == k:
                ex.lex = lex
    full = _lexicon(total)
    for ex in dev + test:
        ex.lex = full
    print(f"  name-gender lexicon: {len(full)} names learned from train (cross-fitted for train); "
          f"static lists: {len(MALE_NAMES)} male / {len(FEMALE_NAMES)} female "
          f"({'incl. NLTK names corpus' if _NLTK_OK else 'NLTK names corpus not found'})")


def refresh_genders(exs):
    for ex in exs:
        for c in ex.cands:
            c.gender = np_gender(ex.toks[c.s:c.e], ex.lex)


PRON_GENDER = {"he": "M", "him": "M", "his": "M", "himself": "M",
               "she": "F", "her": "F", "hers": "F", "herself": "F"}


def np_gender(toks, learned=None):
    """Gender of an NP from titles / learned names / gendered nouns / first names. None = unknown."""
    learned = learned or {}
    for t in toks:
        w = t.text.lower().rstrip(".")
        if t.tag in ("DT", "PRP$", "CD", "PRP"):
            continue
        if t.tag.startswith("NNP"):
            if w in TITLE_MALE:
                return "M"
            if w in TITLE_FEMALE:
                return "F"
            if w in learned:
                return learned[w]
            if w in MALE_NAMES:
                return "M"
            if w in FEMALE_NAMES:
                return "F"
        elif t.tag.startswith("NN"):
            if w in MALE_WORDS:
                return "M"
            if w in FEMALE_WORDS:
                return "F"
    return None


# --------------------------------------------------------------------------------------
# Parse-tree data structure (Penn-Treebank style constituency tree)
# --------------------------------------------------------------------------------------
class Node:
    """Tree node. A leaf is a pre-terminal: label = POS tag, word = token, idx = token index."""
    __slots__ = ("label", "children", "word", "idx", "parent", "lo", "hi")

    def __init__(self, label, children=None, word=None, idx=None):
        self.label = label
        self.children = children or []
        self.word = word
        self.idx = idx
        self.parent = None
        if word is not None:
            self.lo = self.hi = idx
        else:
            for c in self.children:
                c.parent = self
            self.lo = self.children[0].lo if self.children else -1
            self.hi = self.children[-1].hi if self.children else -1

    def is_leaf(self):
        return self.word is not None


def parse_bracketed(s, start=0):
    """'(S (NP (NNP John)) (VP (VBD left)))'  ->  Node tree (leaf idx starts at `start`)."""
    toks = re.findall(r"\(|\)|[^\s()]+", s)
    pos = [0]
    counter = [start]

    def parse():
        assert toks[pos[0]] == "("
        pos[0] += 1
        label = toks[pos[0]]
        pos[0] += 1
        if toks[pos[0]] not in ("(", ")"):
            word = toks[pos[0]]
            pos[0] += 1
            assert toks[pos[0]] == ")"
            pos[0] += 1
            n = Node(label, word=word, idx=counter[0])
            counter[0] += 1
            return n
        kids = []
        while toks[pos[0]] == "(":
            kids.append(parse())
        pos[0] += 1
        return Node(label, kids)

    return parse()


def from_stanza_tree(t, counter):
    if t.is_preterminal():
        n = Node(t.label, word=t.children[0].label, idx=counter[0])
        counter[0] += 1
        return n
    return Node(t.label, [from_stanza_tree(c, counter) for c in t.children])


def to_book_tree(n):
    """Copy of a Penn-Treebank tree in the J&M / Hobbs style: every NP that has a determiner,
    possessor or noun-modifiers gets a Nominal node under it, and a possessive pronoun gets its
    own NP:   (NP (PRP$ his) (NN dog))  ->  (NP (NP (PRP$ his)) (Nominal (NN dog)))."""
    if n.is_leaf():
        return Node(n.label, word=n.word, idx=n.idx)
    kids = [to_book_tree(c) for c in n.children]
    if n.label == "NP":
        i, pre = 0, []
        while i < len(kids) and (kids[i].label in ("DT", "PDT", "PRP$") or
                                 (kids[i].label == "NP" and kids[i].children
                                  and kids[i].children[-1].label == "POS")):
            pre.append(Node("NP", [kids[i]]) if kids[i].label == "PRP$" else kids[i])
            i += 1
        rest = kids[i:]
        has_noun = any(k.is_leaf() and k.label.startswith("NN") for k in rest)
        if rest and has_noun and (pre or any(not k.is_leaf() for k in rest)):
            rest = [Node("Nominal", rest)]
        kids = pre + rest
    return Node(n.label, kids)


class Sent:
    def __init__(self, tree, first, last):
        self.tree, self.first, self.last = tree, first, last
        self.leaves, self.nps = [], []
        self.htree, self.hleaves = None, []
        if tree is not None:
            stack = [tree]
            while stack:
                n = stack.pop()
                if n.is_leaf():
                    self.leaves.append(n)
                else:
                    if n.label == "NP":
                        self.nps.append(n)
                    stack.extend(reversed(n.children))
            if len(self.leaves) != last - first + 1:      # tokenisation mismatch -> no tree
                self.tree, self.leaves, self.nps = None, [], []
            else:
                self.htree = to_book_tree(tree)           # tree used by Hobbs' algorithm
                st = [self.htree]
                while st:
                    n = st.pop()
                    if n.is_leaf():
                        self.hleaves.append(n)
                    else:
                        st.extend(reversed(n.children))


# --------------------------------------------------------------------------------------
# Stanza pipeline (tokenise + POS tag + constituency parse), with on-disk caching
# --------------------------------------------------------------------------------------
def stanza_to_parse(doc):
    sents, gidx = [], 0
    for s in doc.sentences:
        words = []
        for tok in s.tokens:
            for w in tok.words:
                words.append((w.text, w.xpos or w.upos, tok.start_char, tok.end_char))
        tree = None
        cons = getattr(s, "constituency", None)
        if cons is not None:
            try:
                counter = [gidx]
                tree = from_stanza_tree(cons, counter)
                if counter[0] - gidx != len(words):
                    tree = None
            except Exception:
                tree = None
        sents.append({"words": words, "tree": tree})
        gidx += len(words)
    return sents


def parse_rows(rows, cache_path, use_gpu=False, batch=32):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if len(cached) == len(rows):
            print(f"  loaded parses from {cache_path}")
            return cached
    try:
        import stanza
    except ImportError:
        sys.exit("Stanza is required:  pip install stanza  (see README)")
    nlp = stanza.Pipeline("en", processors="tokenize,pos,constituency", use_gpu=use_gpu,
                          verbose=False)
    out, t0 = [], time.time()
    for b in range(0, len(rows), batch):
        part = rows[b:b + batch]
        docs = nlp([stanza.Document([], text=r["Text"]) for r in part])
        out.extend(stanza_to_parse(d) for d in docs)
        print(f"  parsed {len(out)}/{len(rows)}  ({time.time() - t0:.0f}s)", end="\r")
    print()
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(out, f)
    return out


# --------------------------------------------------------------------------------------
# Example construction (Problem 1: candidate noun phrases from POS tags)
# --------------------------------------------------------------------------------------
class NP:
    pass


class Example:
    pass


def chunk_nps(toks, first, last):
    """POS-tag NP chunker:  (DT|PRP$)? (JJ*|CD)* (NN|NNS|NNP|NNPS)+   -> list of (start, end_excl)."""
    out, i = [], first
    while i <= last:
        j = i
        if toks[j].tag in ("DT", "PRP$"):
            j += 1
        while j <= last and (toks[j].tag.startswith("JJ") or toks[j].tag == "CD"):
            j += 1
        k = j
        while k <= last and toks[k].tag.startswith("NN"):
            k += 1
        if k > j:
            out.append((i, k))
            i = k
        else:
            i += 1
    return out


def overlap(a0, a1, b0, b1):
    return a0 < b1 and b0 < a1


def np_role(node):
    """Grammatical role of an NP node from the parse tree."""
    if node is None or node.parent is None:
        return "none"
    if node.children and node.children[-1].label == "POS":
        return "poss"
    p = node.parent
    if p.label in S_LABELS:
        i = next(k for k, x in enumerate(p.children) if x is node)
        return "subj" if any(x.label == "VP" for x in p.children[i + 1:]) else "other"
    if p.label == "VP":
        return "obj"
    if p.label == "PP":
        return "pp"
    if p.label == "NP":
        return "np_mod"
    return "other"


def tight_np(sent, s, e):
    best = None
    for n in sent.nps:
        if n.lo <= s and n.hi >= e - 1 and (best is None or n.hi - n.lo < best.hi - best.lo):
            best = n
    return best


def build_example(row, parse, restrict_ab=False):
    ex = Example()
    ex.id, ex.text, ex.pron = row["ID"], row["Text"], row["Pronoun"]
    ex.p_char = int(row["Pronoun-offset"])
    ex.toks, ex.sents = [], []
    for si, sd in enumerate(parse):
        first = len(ex.toks)
        for (w, t, cs, ce) in sd["words"]:
            ex.toks.append(Tok(w, t, cs, ce, si))
        ex.sents.append(Sent(sd["tree"], first, len(ex.toks) - 1))
    # pronoun token
    ex.p_idx = -1
    for i, t in enumerate(ex.toks):
        if t.cs <= ex.p_char < t.ce:
            ex.p_idx = i
            break
    if ex.p_idx < 0:
        for i, t in enumerate(ex.toks):
            if t.cs >= ex.p_char:
                ex.p_idx = i
                break
    ex.p_idx = max(ex.p_idx, 0)
    ex.p_sent = ex.toks[ex.p_idx].sent if ex.toks else 0
    ex.pron_lower = ex.pron.lower()
    ex.pron_tag = ex.toks[ex.p_idx].tag if ex.toks else "PRP"
    ex.pron_gender = PRON_GENDER.get(ex.pron_lower)
    # gold mentions
    ex.gold = []
    for key in ("A", "B"):
        off = int(row[f"{key}-offset"])
        ex.gold.append((key, off, off + len(row[key]), row[f"{key}-coref"].strip().upper() == "TRUE"))
    ex.gold_n = sum(1 for g in ex.gold if g[3])
    # candidates
    ex.cands = []
    for si, sent in enumerate(ex.sents):
        if not ex.toks:
            break
        for (s, e) in chunk_nps(ex.toks, sent.first, sent.last):
            if s <= ex.p_idx < e:
                continue
            c = NP()
            c.s, c.e, c.sent = s, e, si
            c.cs, c.ce = ex.toks[s].cs, ex.toks[e - 1].ce
            c.text = ex.text[c.cs:c.ce]
            c.head_tag, c.head_word = ex.toks[e - 1].tag, ex.toks[e - 1].text
            c.has_det = ex.toks[s].tag == "DT"
            c.has_poss = ex.toks[s].tag == "PRP$"
            c.gender = np_gender(ex.toks[s:e])
            c.label = int(any(g[3] and overlap(c.cs, c.ce, g[1], g[2]) for g in ex.gold))
            c.ov_false = int(any((not g[3]) and overlap(c.cs, c.ce, g[1], g[2]) for g in ex.gold))
            c.in_ab = any(overlap(c.cs, c.ce, g[1], g[2]) for g in ex.gold)
            node = tight_np(sent, s, e) if sent.tree is not None else None
            c.role = np_role(node)
            ex.cands.append(c)
    if restrict_ab:
        ex.cands = [c for c in ex.cands if c.in_ab]
    # pronoun's own syntactic role
    ex.pron_role = "none"
    sent = ex.sents[ex.p_sent] if ex.sents else None
    if sent is not None and sent.tree is not None:
        leaf = next((l for l in sent.leaves if l.idx == ex.p_idx), None)
        n = leaf.parent if leaf is not None else None
        while n is not None and n.label != "NP":
            n = n.parent
        ex.pron_role = np_role(n)
    ex.hobbs_raw, ex.hobbs = [], []
    return ex


def is_compatible(ex, c):
    """Agreement check used by Hobbs and as an LR feature: number, gender, person-ness."""
    if c.head_tag in ("NNS", "NNPS"):
        return False
    if c.gender is not None and ex.pron_gender is not None and c.gender != ex.pron_gender:
        return False
    return (c.head_tag.startswith("NNP") or c.gender is not None
            or c.head_word.lower() in PERSON_NOUNS)


# --------------------------------------------------------------------------------------
# Problem 7: Hobbs' algorithm (J&M 2nd ed., Section 21.6.1) on constituency parses
# --------------------------------------------------------------------------------------
def _up_to_np_or_s(node):
    child, cur = node, node.parent
    while cur is not None:
        if cur.label == "NP" or cur.label in S_LABELS:
            return cur, child
        child, cur = cur, cur.parent
    return None, child


def _has_s_ancestor(node):
    cur = node.parent
    while cur is not None:
        if cur.label in S_LABELS:
            return True
        cur = cur.parent
    return False


def _left_bfs(X, pc, require_between):
    """Steps 3 / 7: branches below X to the LEFT of the path, left-to-right breadth-first."""
    out = []
    idx = next(k for k, c in enumerate(X.children) if c is pc)
    q = deque((c, False) for c in X.children[:idx])
    while q:
        n, between = q.popleft()
        if n.is_leaf():
            continue
        if n.label == "NP" and (between or not require_between):
            out.append(n)
        cb = between or n.label == "NP" or n.label in S_LABELS
        q.extend((c, cb) for c in n.children)
    return out


def _right_bfs(X, pc):
    """Step 8: branches of S to the RIGHT of the path; do not descend below any NP or S."""
    out = []
    idx = next(k for k, c in enumerate(X.children) if c is pc)
    q = deque(X.children[idx + 1:])
    while q:
        n = q.popleft()
        if n.is_leaf():
            continue
        if n.label == "NP":
            out.append(n)
            continue
        if n.label in S_LABELS:
            continue
        q.extend(n.children)
    return out


def _passes_through_nominal(X, pc):
    """Step 6 test: did the path from the pronoun reach X through the Nominal that X dominates?"""
    return pc.label == "Nominal"


def hobbs_nodes(ex):
    """NP nodes in the order Hobbs' algorithm proposes them (agreement NOT applied here).
    Steps follow J&M 2nd ed. Section 21.6.1 on a tree with Nominal nodes (see to_book_tree)."""
    sent = ex.sents[ex.p_sent] if ex.sents else None
    if sent is None or sent.htree is None:
        return []
    leaf = next((l for l in sent.hleaves if l.idx == ex.p_idx), None)
    if leaf is None:
        return []
    props = []
    # Step 1: begin at the NP node immediately dominating the pronoun
    n0 = leaf.parent if leaf.parent is not None and leaf.parent.label == "NP" else leaf
    # Step 2: go up to the first NP or S node; call it X, and the path p
    X, pc = _up_to_np_or_s(n0)
    if X is not None:
        # Step 3: left of the path, breadth-first; propose NPs that have an NP or S between them and X
        props += _left_bfs(X, pc, require_between=True)
        while True:
            # Step 4: if X is the highest S in the sentence, go to the previous sentences
            if X.label in S_LABELS and not _has_s_ancestor(X):
                break
            # Step 5: go up to the first NP or S node; call it X, the path p
            X2, pc2 = _up_to_np_or_s(X)
            if X2 is None:
                break
            # Step 6: if X is an NP and p did not pass through the Nominal X dominates, propose X
            if X2.label == "NP" and not _passes_through_nominal(X2, pc2):
                props.append(X2)
            # Step 7: left of the path, breadth-first; propose any NP encountered
            props += _left_bfs(X2, pc2, require_between=False)
            # Step 8: if X is an S, right of the path, not below any NP or S; propose any NP
            if X2.label in S_LABELS:
                props += _right_bfs(X2, pc2)
            X = X2                                                           # Step 9: go to step 4
    # Step 4 (previous sentences): most recent first, each tree left-to-right breadth-first
    for j in range(ex.p_sent - 1, -1, -1):
        t = ex.sents[j].htree
        if t is None:
            continue
        q = deque([t])
        while q:
            n = q.popleft()
            if n.is_leaf():
                continue
            if n.label == "NP":
                props.append(n)
            q.extend(n.children)
    return props


def np_head_idx(node):
    """Token index of the head noun of an NP node (descends into Nominal / first NP child)."""
    heads = []
    for c in node.children:
        if c.label == "Nominal":
            h = np_head_idx(c)
            if h is not None:
                return h
        elif c.is_leaf() and c.label.startswith("NN"):
            heads.append(c.idx)
        elif heads:
            break                      # modifiers (PP, SBAR ...) after the head noun
    if heads:
        return heads[-1]
    first_np = next((c for c in node.children if c.label in ("NP", "Nominal")), None)
    return np_head_idx(first_np) if first_np is not None else None


def node_to_cand(ex, node):
    """Map a proposed NP node to the POS-chunk candidate that contains the node's head noun."""
    h = np_head_idx(node)
    if h is not None:
        for i, c in enumerate(ex.cands):
            if c.s <= h < c.e:
                return i
    inside = [i for i, c in enumerate(ex.cands) if c.s >= node.lo and c.e - 1 <= node.hi]
    return inside[0] if inside else None


def run_hobbs(ex):
    raw, seen = [], set()
    for node in hobbs_nodes(ex):
        ci = node_to_cand(ex, node)
        if ci is not None and ci not in seen:
            seen.add(ci)
            raw.append(ci)
    ex.hobbs_raw = raw
    ex.hobbs = [ci for ci in raw if is_compatible(ex, ex.cands[ci])]


# --------------------------------------------------------------------------------------
# Features for the (pronoun, candidate NP) pairs
# --------------------------------------------------------------------------------------
def bucket(v, edges):
    for e in edges:
        if v <= e:
            return str(e)
    return f">{edges[-1]}"


def compute_features(ex):
    p = ex.p_idx
    n = len(ex.cands)
    ex.compat = [is_compatible(ex, c) for c in ex.cands]
    first_pos = {}
    cnt = Counter()
    for c in ex.cands:
        h = c.head_word.lower()
        cnt[h] += 1
        first_pos[h] = min(first_pos.get(h, 10 ** 9), c.s)
    preceding = sorted([i for i, c in enumerate(ex.cands) if c.e - 1 < p],
                       key=lambda i: -ex.cands[i].e)
    prec_rank = {i: r for r, i in enumerate(preceding)}
    comp_prec = [i for i in preceding if ex.compat[i]]
    following = sorted([i for i, c in enumerate(ex.cands) if c.s > p], key=lambda i: ex.cands[i].s)
    foll_rank = {i: r for r, i in enumerate(following)}
    hrank = {ci: r for r, ci in enumerate(ex.hobbs)}
    hraw = set(ex.hobbs_raw)
    ex.feats = []
    for ci, c in enumerate(ex.cands):
        f = {}
        before = (c.e - 1) < p
        tokdist = p - (c.e - 1) if before else c.s - p
        sd = abs(c.sent - ex.p_sent)
        f[f"before={before}"] = 1
        f[f"tokdist={bucket(tokdist, (1, 2, 3, 5, 8, 12, 20, 35))}"] = 1
        f[f"sentdist={min(sd, 3)}"] = 1
        f[f"before&sentdist={before}&{min(sd, 3)}"] = 1
        between = prec_rank[ci] if before else foll_rank.get(ci, 0)
        f[f"n_between={bucket(between, (0, 1, 2, 3, 5, 8))}"] = 1
        if before and prec_rank[ci] == 0:
            f["nearest_preceding=True"] = 1
        # agreement
        gm = "unk"
        if c.gender is not None and ex.pron_gender is not None:
            gm = "match" if c.gender == ex.pron_gender else "mismatch"
        f[f"gender_match={gm}"] = 1
        f[f"pron={ex.pron_lower}&cand_gender={c.gender}"] = 1
        f[f"plural={c.head_tag in ('NNS', 'NNPS')}"] = 1
        f[f"compatible={ex.compat[ci]}"] = 1
        if ex.compat[ci] and before:
            cr = sum(1 for j in comp_prec if prec_rank[j] < prec_rank[ci])
            f[f"compat_rank={min(cr, 3)}"] = 1
        if before:
            comp_between = sum(1 for j in comp_prec if prec_rank[j] < prec_rank[ci] and j != ci)
            f[f"compat_competitors_between={min(comp_between, 2)}"] = 1
        # form of the NP
        proper = c.head_tag.startswith("NNP")
        f[f"proper={proper}"] = 1
        f[f"head_tag={c.head_tag}"] = 1
        f[f"det={c.has_det}"] = 1
        f[f"poss_det={c.has_poss}"] = 1
        f[f"np_len={min(c.e - c.s, 4)}"] = 1
        if not proper:
            f[f"head_word={c.head_word.lower()}"] = 1
        # salience
        h = c.head_word.lower()
        f[f"mentions={min(cnt[h], 3)}"] = 1
        f[f"first_mention={c.s == first_pos[h]}"] = 1
        if ci == 0:
            f["first_candidate=True"] = 1
        f[f"in_first_sentence={c.sent == 0}"] = 1
        # syntax (parse tree)
        f[f"cand_role={c.role}"] = 1
        f[f"pron_role={ex.pron_role}"] = 1
        f[f"cand_role&pron_role={c.role}&{ex.pron_role}"] = 1
        f[f"cand_role&sentdist={c.role}&{min(sd, 2)}"] = 1
        f[f"pron_tag={ex.pron_tag}&before={before}"] = 1
        # Hobbs-derived
        if ci in hrank:
            f[f"hobbs_rank={min(hrank[ci], 5)}"] = 1
        else:
            f["hobbs_rank=none"] = 1
        f[f"hobbs_reached={ci in hraw}"] = 1
        ex.feats.append(f)


class Featurizer:
    def fit(self, exs, min_count=3):
        counts = Counter()
        for ex in exs:
            for f in ex.feats:
                counts.update(f.keys())
        self.names = sorted(k for k, v in counts.items() if v >= min_count)
        self.index = {k: i for i, k in enumerate(self.names)}
        return self

    def transform(self, exs):
        rows, cols, vals, y, offsets = [], [], [], [], []
        r = 0
        for ex in exs:
            start = r
            for c, f in zip(ex.cands, ex.feats):
                for k, v in f.items():
                    j = self.index.get(k)
                    if j is not None:
                        rows.append(r)
                        cols.append(j)
                        vals.append(v)
                y.append(c.label)
                r += 1
            offsets.append((start, r))
        X = sp.csr_matrix((vals, (rows, cols)), shape=(r, len(self.names)), dtype=np.float64)
        return X, np.array(y, dtype=np.float64), offsets


# --------------------------------------------------------------------------------------
# Logistic Regression implemented from scratch (numpy; Adam on weighted, L2-regularised log loss)
# --------------------------------------------------------------------------------------
class LogisticRegressionScratch:
    def __init__(self, lr=0.05, l2=1e-3, epochs=300, pos_weight=1.0):
        self.lr, self.l2, self.epochs, self.pos_weight = lr, l2, epochs, pos_weight

    def fit(self, X, y):
        n, d = X.shape
        XT = X.T.tocsr()
        w, b = np.zeros(d), 0.0
        sw = np.where(y == 1, self.pos_weight, 1.0)
        sw = sw / sw.mean()
        mw, vw, mb, vb = np.zeros(d), np.zeros(d), 0.0, 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            p = expit(X @ w + b)
            g = (p - y) * sw / n
            gw = XT @ g + self.l2 * w          # gradient of  mean loss + (l2/2)||w||^2
            gb = g.sum()
            mw = b1 * mw + (1 - b1) * gw
            vw = b2 * vw + (1 - b2) * gw * gw
            mb = b1 * mb + (1 - b1) * gb
            vb = b2 * vb + (1 - b2) * gb * gb
            w -= self.lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
            b -= self.lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
        self.coef_, self.intercept_ = w, b
        return self

    def predict_proba(self, X):
        return expit(X @ self.coef_ + self.intercept_)


class SklearnLR:
    """Thin wrapper so scikit-learn plugs into the same pipeline (extra credit)."""

    def __init__(self, C=1.0, class_weight=None):
        from sklearn.linear_model import LogisticRegression
        self.m = LogisticRegression(C=C, class_weight=class_weight, max_iter=3000)

    def fit(self, X, y):
        self.m.fit(X, y)
        self.coef_, self.intercept_ = self.m.coef_[0], float(self.m.intercept_[0])
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------
def evaluate(exs, preds):
    n_pred = n_corr = n_gold = n_neither_ok = n_res = 0
    for ex, p in zip(exs, preds):
        has = ex.gold_n > 0
        n_gold += ex.gold_n
        n_res += has
        if p is not None:
            n_pred += 1
            n_corr += ex.cands[p].label
        elif not has:
            n_neither_ok += 1
    prec = n_corr / n_pred if n_pred else 0.0
    rec = n_corr / n_gold if n_gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=prec, recall=rec, f1=f1,
                acc_all=(n_corr + n_neither_ok) / len(exs),
                acc_resolvable=n_corr / n_res if n_res else 0.0,
                n=len(exs), n_pred=n_pred, n_correct=int(n_corr), n_gold=n_gold)


def decode(probs, offsets, thr):
    preds = []
    for (a, b) in offsets:
        if b == a:
            preds.append(None)
            continue
        k = int(np.argmax(probs[a:b]))
        preds.append(k if probs[a + k] >= thr else None)
    return preds


def correct_vec(exs, preds):
    return [p is not None and ex.cands[p].label == 1 for ex, p in zip(exs, preds)]


def fmt_metrics(m):
    return (f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
            f"acc_all={m['acc_all']:.3f} acc_resolvable={m['acc_resolvable']:.3f}")


def print_table(title, rows):
    print(f"\n=== {title} ===")
    print(f"{'method':<34}{'P':>7}{'R':>7}{'F1':>7}{'acc_all':>9}{'acc_res':>9}")
    for name, m in rows:
        print(f"{name:<34}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}"
              f"{m['acc_all']:>9.3f}{m['acc_resolvable']:>9.3f}")


# --------------------------------------------------------------------------------------
# Problems 2 & 3 (baselines)
# --------------------------------------------------------------------------------------
def random_baseline(exs, runs=100, seed=0):
    res = []
    for r in range(runs):
        rng = random.Random(seed + r)
        preds = [rng.randrange(len(ex.cands)) if ex.cands else None for ex in exs]
        res.append(evaluate(exs, preds))
    keys = res[0].keys()
    avg = {k: float(np.mean([m[k] for m in res])) for k in keys}
    std = {k: float(np.std([m[k] for m in res])) for k in ("acc_all", "acc_resolvable", "f1")}
    return avg, std


def most_recent_pred(ex):
    if not ex.cands:
        return None
    before = [i for i, c in enumerate(ex.cands) if c.e - 1 < ex.p_idx]
    if before:
        return max(before, key=lambda i: ex.cands[i].e)
    return min(range(len(ex.cands)), key=lambda i: ex.cands[i].s)   # nearest following NP


def hobbs_pred(ex):
    return ex.hobbs[0] if ex.hobbs else None


def hobbs_noagree_pred(ex):
    return ex.hobbs_raw[0] if ex.hobbs_raw else None


# --------------------------------------------------------------------------------------
# Problem 4 / extra credit: training, tuning (dev), evaluation (test)
# --------------------------------------------------------------------------------------
THRESHOLDS = [0.01, 0.02, 0.03] + [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]


def grid_for(backend):
    if backend == "scratch":
        return [dict(lr=lr, l2=l2, pos_weight=pw, epochs=ep)
                for lr in (0.02, 0.05, 0.1) for l2 in (1e-3, 1e-2, 3e-2, 1e-1)
                for pw in (1.0, 3.0) for ep in (300, 600)]
    return [dict(C=C, class_weight=cw) for C in (0.001, 0.01, 0.1, 1.0, 10.0)
            for cw in (None, "balanced")]


def train_and_tune(backend, Xtr, ytr, dev, Xdv, dv_off):
    make = LogisticRegressionScratch if backend == "scratch" else SklearnLR
    best = None
    for params in grid_for(backend):
        model = make(**params).fit(Xtr, ytr)
        probs = model.predict_proba(Xdv)
        for thr in THRESHOLDS:
            m = evaluate(dev, decode(probs, dv_off, thr))
            key = (m["f1"], m["acc_all"])
            if best is None or key > best[0]:
                best = (key, params, thr, model, m)
    return best[1], best[2], best[3], best[4]


FEATURE_DOC = {
    "gender_match=match": "candidate's gender (from title / gendered noun / first-name list) agrees with the pronoun - the strongest cue for he/she/his/her.",
    "gender_match=mismatch": "candidate's gender conflicts with the pronoun, so it is almost never the antecedent (large negative weight).",
    "compatible=True": "candidate passes number + gender + person-ness agreement.",
    "compatible=False": "candidate violates agreement (plural, wrong gender, or not person-like).",
    "nearest_preceding=True": "closest NP before the pronoun - recency / proximity preference.",
    "proper=True": "proper-noun head - GAP antecedents are almost always named people.",
    "proper=False": "common-noun head ('the album', 'the team') - rarely a person-name antecedent.",
    "cand_role=subj": "candidate is a grammatical subject - subjects are the most salient antecedents.",
    "first_mention=True": "candidate is the first mention of its head word in the passage (sign of the weight shows whether first or repeated mentions are favoured).",
    "nearest_compatible": "closest agreeing NP before the pronoun.",
}
FEATURE_DOC_PREFIX = {
    "hobbs_rank": "position in Hobbs' ordered list of agreeing proposals (0 = Hobbs' first choice); 'none' = Hobbs never reaches it.",
    "tokdist": "token distance between candidate and pronoun; near candidates are preferred.",
    "sentdist": "sentence distance; same / previous sentence antecedents dominate.",
    "n_between": "number of other candidate NPs between candidate and pronoun (competition).",
    "compat_rank": "rank of the candidate among agreeing NPs before the pronoun (0 = nearest).",
    "compat_competitors_between": "agreeing NPs closer to the pronoun than this candidate.",
    "before&sentdist": "candidate position relative to pronoun combined with sentence distance.",
    "before": "candidate precedes the pronoun (anaphora) vs follows it (cataphora).",
    "mentions": "how often the candidate's head word occurs in the passage (repeated mentions = salient entity).",
    "head_tag": "POS tag of the head word (NNP = person/organisation names).",
    "cand_role&pron_role": "grammatical-role parallelism between candidate and pronoun (subject-subject etc.).",
    "cand_role": "grammatical role of the candidate in the parse tree.",
    "pron_role": "grammatical role of the pronoun.",
    "pron=": "pronoun x candidate-gender interaction (e.g. 'she' + female name).",
    "hobbs_reached": "whether Hobbs' traversal reaches the candidate at all.",
    "head_word": "lexical identity of a common-noun head.",
    "plural": "candidate is plural (cannot be the antecedent of he/she).",
    "det": "candidate has a determiner.",
    "np_len": "length of the NP in tokens.",
}


def describe(feat):
    if feat in FEATURE_DOC:
        return FEATURE_DOC[feat]
    for pre, txt in FEATURE_DOC_PREFIX.items():
        if feat.startswith(pre):
            return txt
    return ""


def write_weights(path, names, w, b):
    order = np.argsort(-w)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"intercept\t{b:.6f}\n")
        for i in order:
            f.write(f"{w[i]:.6f}\t{names[i]}\n")


def print_top_features(backend, names, w):
    order = np.argsort(-w)
    print(f"\n--- Problem 5 [{backend}]: top-5 features by weight ---")
    for r, i in enumerate(order[:5], 1):
        print(f"{r}. {names[i]:<40} weight = {w[i]:+.4f}   {describe(names[i])}")
    print(f"--- bottom-5 (strongest evidence AGAINST a candidate) ---")
    for r, i in enumerate(order[::-1][:5], 1):
        print(f"{r}. {names[i]:<40} weight = {w[i]:+.4f}   {describe(names[i])}")


# --------------------------------------------------------------------------------------
# Problem 6: error analysis
# --------------------------------------------------------------------------------------
def error_category(ex, pred):
    if ex.gold_n == 0:
        return None if pred is None else "spurious prediction on a 'Neither' pronoun"
    if pred is not None and ex.cands[pred].label:
        return None
    if not any(c.label for c in ex.cands):
        return "gold antecedent not among extracted candidates (chunker / POS error)"
    if pred is None:
        return "no prediction (score below threshold / Hobbs found nothing)"
    c = ex.cands[pred]
    if c.ov_false:
        return "confused with the other named person (A vs B)"
    if c.gender is not None and ex.pron_gender is not None and c.gender != ex.pron_gender:
        return "chose a candidate of the wrong gender"
    return "chose some other NP (non-name / non-entity)"


def context(ex, width=140):
    a = max(0, ex.p_char - width)
    b = min(len(ex.text), ex.p_char + len(ex.pron) + width)
    t = ex.text
    return (t[a:ex.p_char] + "[[" + t[ex.p_char:ex.p_char + len(ex.pron)] + "]]"
            + t[ex.p_char + len(ex.pron):b]).replace("\n", " ")


def analyze_errors(name, exs, preds, out_path, n_show=40):
    cats = Counter()
    lines = []
    for ex, p in zip(exs, preds):
        cat = error_category(ex, p)
        if cat:
            cats[cat] += 1
            gold = [g[0] + ":" + ex.text[g[1]:g[2]] for g in ex.gold if g[3]] or ["Neither"]
            lines.append((cat, ex, p, gold))
    total_err = sum(cats.values())
    print(f"\n--- Problem 6 [{name}]: {total_err} errors out of {len(exs)} ---")
    for cat, k in cats.most_common():
        print(f"  {k:5d}  ({100 * k / max(total_err, 1):4.1f}%)  {cat}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Error analysis for {name}\n")
        for cat, k in cats.most_common():
            f.write(f"{k}\t{cat}\n")
        f.write("\n")
        shown = Counter()
        for cat, ex, p, gold in lines:
            if shown[cat] >= n_show // max(len(cats), 1) + 3:
                continue
            shown[cat] += 1
            pred_txt = ex.cands[p].text if p is not None else "<none>"
            f.write(f"[{cat}]\n  id={ex.id}  pronoun={ex.pron}\n  gold={gold}  predicted={pred_txt!r}\n"
                    f"  ...{context(ex)}...\n\n")
    return cats


# --------------------------------------------------------------------------------------
# Problem 8: LR vs Hobbs comparison
# --------------------------------------------------------------------------------------
def compare(exs, lr_preds, hb_preds, lr_name, out_path):
    lc, hc = correct_vec(exs, lr_preds), correct_vec(exs, hb_preds)
    both = sum(a and b for a, b in zip(lc, hc))
    lr_only = sum(a and not b for a, b in zip(lc, hc))
    hb_only = sum(b and not a for a, b in zip(lc, hc))
    neither = sum((not a) and (not b) for a, b in zip(lc, hc))
    print(f"\n--- Problem 8: {lr_name} vs Hobbs (correct-antecedent agreement) ---")
    print(f"  both correct: {both}   {lr_name} only: {lr_only}   Hobbs only: {hb_only}   both wrong: {neither}")

    def grp(key_fn):
        g = defaultdict(lambda: [0, 0, 0])
        for ex, a, b in zip(exs, lc, hc):
            if ex.gold_n == 0:
                continue
            k = key_fn(ex)
            g[k][0] += 1
            g[k][1] += a
            g[k][2] += b
        return g

    def gold_sd(ex):
        s = next((c.sent for c in ex.cands if c.label), None)
        if s is None:
            return "not extracted"
        d = ex.p_sent - s
        return "after pronoun" if d < 0 else ("same sentence" if d == 0 else ("previous sentence" if d == 1 else "2+ sentences back"))

    for title, fn in (("by pronoun", lambda ex: ex.pron_lower), ("by gold-antecedent distance", gold_sd)):
        print(f"  accuracy {title} (resolvable examples only):")
        print(f"    {'group':<22}{'n':>6}  {lr_name:>20}{'Hobbs':>10}")
        for k, (n, a, b) in sorted(grp(fn).items()):
            print(f"    {k:<22}{n:>6}  {a / n:>20.3f}{b / n:>10.3f}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Disagreements between {lr_name} and Hobbs (qualitative analysis)\n\n")
        shown = Counter()
        for ex, a, b, pl, ph in zip(exs, lc, hc, lr_preds, hb_preds):
            if a == b:
                continue
            tag = f"{lr_name} right, Hobbs wrong" if a else f"Hobbs right, {lr_name} wrong"
            if shown[tag] >= 30:
                continue
            shown[tag] += 1
            gold = [g[0] + ":" + ex.text[g[1]:g[2]] for g in ex.gold if g[3]] or ["Neither"]
            f.write(f"[{tag}] id={ex.id} pronoun={ex.pron} gold={gold}\n"
                    f"  {lr_name}={ex.cands[pl].text if pl is not None else '<none>'!r}  "
                    f"Hobbs={ex.cands[ph].text if ph is not None else '<none>'!r}\n"
                    f"  ...{context(ex)}...\n\n")
    return dict(both=both, lr_only=lr_only, hobbs_only=hb_only, both_wrong=neither)


# --------------------------------------------------------------------------------------
# Data loading / main
# --------------------------------------------------------------------------------------
def load_gap(path, limit=None):
    """Reads GAP files whether they are tab-separated (.tsv) or comma-separated (.csv)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        delim = "\t" if header.count("\t") > header.count(",") else ","
        rows = list(csv.DictReader(f, delimiter=delim))
    if rows and "Text" not in rows[0]:
        sys.exit(f"{path}: expected GAP columns (ID, Text, Pronoun, ...), found {list(rows[0].keys())}")
    for r in rows:
        r["A-coref"] = str(r["A-coref"])
        r["B-coref"] = str(r["B-coref"])
    return rows[:limit] if limit else rows


def load_split(name, path, args):
    print(f"[{name}] {path}")
    rows = load_gap(path, args.limit)
    cache = os.path.join(args.cache, f"{name}_{len(rows)}.pkl")
    parses = parse_rows(rows, cache, use_gpu=args.gpu)
    return [build_example(r, p, restrict_ab=args.restrict_ab) for r, p in zip(rows, parses)]


def finalize(exs):
    """Needs the final gender lexicon: Hobbs agreement filtering + feature extraction."""
    for ex in exs:
        run_hobbs(ex)
        compute_features(ex)


def candidate_stats(exs):
    n_c = [len(e.cands) for e in exs]
    res = [e for e in exs if e.gold_n > 0]
    cov = sum(any(c.label for c in e.cands) for e in res) / max(len(res), 1)
    return dict(examples=len(exs), avg_candidates=float(np.mean(n_c)),
                with_gold_antecedent=len(res), gold_coverage=cov)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="archive", help="folder with the three GAP files (.csv or .tsv)")
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--dev", default="validation.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--backend", choices=["scratch", "sklearn", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N rows per split (debug)")
    ap.add_argument("--restrict-ab", action="store_true",
                    help="only keep candidate NPs that overlap the GAP-provided A/B spans")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--no-learned-names", action="store_true",
                    help="do not learn a name->gender lexicon from the training set")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    train = load_split("train", os.path.join(args.data_dir, args.train), args)
    dev = load_split("dev", os.path.join(args.data_dir, args.dev), args)
    test = load_split("test", os.path.join(args.data_dir, args.test), args)
    assign_lexicons(train, dev, test, enabled=not args.no_learned_names)
    for part in (train, dev, test):
        refresh_genders(part)
        finalize(part)
    summary = {"args": vars(args)}

    # ---------------- Problem 1 ----------------
    st = candidate_stats(test)
    summary["problem1_candidate_stats_test"] = st
    print("\n=== Problem 1: candidate noun phrases (test set) ===")
    print(f"  {st['examples']} segments, {st['avg_candidates']:.1f} candidate NPs per segment, "
          f"gold antecedent present among candidates for {100 * st['gold_coverage']:.1f}% of resolvable pronouns")
    with open(os.path.join(args.out, "problem1_candidates_test.jsonl"), "w", encoding="utf-8") as f:
        for ex in test:
            f.write(json.dumps(dict(id=ex.id, pronoun=ex.pron, pronoun_offset=ex.p_char,
                                    candidates=[dict(text=c.text, start=c.cs, end=c.ce, is_gold=c.label)
                                                for c in ex.cands]), ensure_ascii=False) + "\n")
    for ex in test[:3]:
        print(f"  e.g. {ex.id}: pronoun={ex.pron!r} candidates={[c.text for c in ex.cands]}")

    rows = []
    # ---------------- Problems 2, 3 ----------------
    avg, std = random_baseline(test, 100, args.seed)
    print(f"\n=== Problem 2: random antecedent, mean of 100 runs: acc_all={avg['acc_all']:.4f} "
          f"(std {std['acc_all']:.4f}), acc_resolvable={avg['acc_resolvable']:.4f} ===")
    rows.append(("Random (mean of 100 runs)", avg))
    mr = [most_recent_pred(ex) for ex in test]
    m_mr = evaluate(test, mr)
    print(f"=== Problem 3: most recent antecedent: acc_all={m_mr['acc_all']:.4f}, "
          f"acc_resolvable={m_mr['acc_resolvable']:.4f} ===")
    rows.append(("Most recent NP", m_mr))
    summary["problem2_random"] = dict(mean=avg, std=std)
    summary["problem3_most_recent"] = m_mr

    # ---------------- Problem 7 (Hobbs) ----------------
    hb = [hobbs_pred(ex) for ex in test]
    m_hb = evaluate(test, hb)
    m_hb_na = evaluate(test, [hobbs_noagree_pred(ex) for ex in test])
    print(f"=== Problem 7: Hobbs (with agreement) {fmt_metrics(m_hb)} ===")
    rows.append(("Hobbs (with agreement)", m_hb))
    rows.append(("Hobbs (no agreement, ablation)", m_hb_na))
    summary["problem7_hobbs"] = dict(with_agreement=m_hb, no_agreement=m_hb_na,
                                     dev=evaluate(dev, [hobbs_pred(ex) for ex in dev]))

    # ---------------- Problems 4, 5, 6, 8 (+ extra credit) ----------------
    fz = Featurizer().fit(train)
    Xtr, ytr, _ = fz.transform(train)
    Xdv, _, dv_off = fz.transform(dev)
    Xte, _, te_off = fz.transform(test)
    print(f"\nLR training matrix: {Xtr.shape[0]} (pronoun, NP) pairs, {Xtr.shape[1]} features, "
          f"{int(ytr.sum())} positives")
    backends = ["scratch", "sklearn"] if args.backend == "both" else [args.backend]
    for backend in backends:
        label = "LR (from scratch)" if backend == "scratch" else "LR (scikit-learn)"
        t0 = time.time()
        params, thr, model, dev_m = train_and_tune(backend, Xtr, ytr, dev, Xdv, dv_off)
        print(f"\n[{label}] best hyper-parameters on dev: {params}, threshold={thr}  "
              f"(dev: {fmt_metrics(dev_m)})  [{time.time() - t0:.0f}s]")
        probs = model.predict_proba(Xte)
        preds = decode(probs, te_off, thr)
        m = evaluate(test, preds)
        print(f"=== Problem 4 [{label}] TEST: {fmt_metrics(m)} ===")
        rows.append((label, m))
        write_weights(os.path.join(args.out, f"problem5_weights_{backend}.txt"),
                      fz.names, model.coef_, model.intercept_)
        print_top_features(label, fz.names, model.coef_)
        cats = analyze_errors(label, test, preds, os.path.join(args.out, f"problem6_errors_{backend}.txt"))
        cmp_ = compare(test, preds, hb, label, os.path.join(args.out, f"problem8_disagreements_{backend}.txt"))
        summary[f"lr_{backend}"] = dict(params={k: str(v) for k, v in params.items()}, threshold=thr,
                                        dev=dev_m, test=m, error_categories=dict(cats), vs_hobbs=cmp_)
    # Hobbs error analysis too (useful for Problem 6/8 discussion)
    analyze_errors("Hobbs", test, hb, os.path.join(args.out, "problem7_hobbs_errors.txt"))

    print_table("Final comparison on the TEST set", rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write("| method | P | R | F1 | acc_all | acc_resolvable |\n|---|---|---|---|---|---|\n")
        for name, m in rows:
            f.write(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                    f"{m['acc_all']:.3f} | {m['acc_resolvable']:.3f} |\n")
    print(f"\nAll outputs written to {args.out}/")


if __name__ == "__main__":
    main()
