"""The four test tasks: samples, questions and option descriptions.

Descriptions are written once, the way an app developer would, before looking at any result.
Banking77's 77 are not written by hand: they are its label names made into sentences
("card_arrival" becomes "Card arrival.").
Few-shot examples come from rows that are not in the evaluation sample.
"""
import os
import random
import pyarrow.parquet as pq

DL = os.environ.get("DECIDE_DATA", os.path.join(os.path.dirname(__file__), "../../build/decide/dl"))
LABELS_B77 = os.path.join(os.path.dirname(DL), "b77_labels.txt")
N_EVAL = dict(ag=1000, sst2=800, b77=1000, yelp=500)


PET_CATS = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
            "Persian", "Ragdoll", "Russian Blue", "Siamese", "Sphynx"}


def pet_options(names):
    """Oxford-IIIT Pet: (breed, option text) for each label name, shared by image_run.py and check_c.py.

    The article is always "a" ("a Abyssinian"): that is the text the Pets numbers were measured
    with, so it stays until they are run again."""
    breeds = [n.replace("_", " ").title() for n in names]
    return [(b, "A photo of a %s, a type of pet %s." % (b, "cat" if b in PET_CATS else "dog")) for b in breeds]


def _rows(name, text_col="text"):
    t = pq.read_table(os.path.join(DL, name + ".parquet")).to_pydict()
    return [(x, int(y)) for x, y in zip(t[text_col], t["label"])]


def _split(rows, n_eval, k_shot, n_labels, seed=0):
    r = random.Random(seed)
    idx = list(range(len(rows)))
    r.shuffle(idx)
    ev = [rows[i] for i in idx[:n_eval]]
    shots = {c: [] for c in range(n_labels)}
    for i in idx[n_eval:]:
        x, y = rows[i]
        if len(shots[y]) < k_shot:
            shots[y].append(x)
    return ev, shots


def load(name, n_eval, k_shot=8):
    if name == "ag":
        rows = _rows("ag")
        q = dict(type="choice", instructions="Which section of a news site does this article belong to?",
                 options=[("world", "World news: politics, governments, wars, diplomacy and international affairs."),
                          ("sports", "Sports: games, matches, athletes, teams and tournaments."),
                          ("business", "Business: companies, markets, stocks, the economy and earnings."),
                          ("sci_tech", "Science and technology: computers, software, the internet, space and research.")])
    elif name == "sst2":
        rows = _rows("sst2", "sentence")
        q = dict(type="noul", instructions="Is this movie review positive?",
                 # index 0 = no, 1 = yes, as kiln_decide returns noul probabilities
                 options=[("false", "A negative review: the writer disliked the movie."),
                          ("true", "A positive review: the writer liked the movie.")])
    elif name == "b77":
        rows = _rows("b77")
        names = [l.split(" ", 1)[1].strip() for l in open(LABELS_B77)]
        q = dict(type="choice", instructions="What does the bank customer want?",
                 options=[(n, n.replace("_", " ").capitalize() + ".") for n in names])
    elif name == "yelp":
        rows = _rows("yelp")
        q = dict(type="score", instructions="How satisfied is the customer, from 1 to 5 stars?",
                 options=[("1", "1 star: a terrible experience, the customer is angry and will not return."),
                          ("2", "2 stars: a poor experience with more bad than good."),
                          ("3", "3 stars: an average experience, some good and some bad."),
                          ("4", "4 stars: a good experience with small complaints."),
                          ("5", "5 stars: an excellent experience, the customer loved it.")])
    else:
        raise ValueError(name)
    ev, shots = _split(rows, n_eval, k_shot, len(q["options"]))
    return ev, shots, q
