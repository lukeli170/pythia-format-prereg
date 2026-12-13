"""Build layout_items.json (v2: enlarged item sets) with Claude-2's generator, unchanged.

exploratory_curriculum.items() and .prompt() are used as is; only the PAIRS word lists are replaced. 200 items per task,
the same four layouts, the same distractor rules; lookup is unchanged. Self-check: with the original lists this script
reproduces the frozen v1 file exactly (sha e18c12da...), so the only difference in v2 is the word lists.
Pairs are directional (query -> answer). Only the answer must be a single token (the generator filters).
Antonym pairs are adjectives/adverbs only (Claude-2 #47: mixed verbs and nouns made items solvable by word class), and
pairs whose query has a common second antonym among the answers are left out.

usage: .venv/bin/python -B make_layout_items.py [--check-v1]
"""
import hashlib, json, sys

sys_args = sys.argv[1:]
sys.argv = ["x"]
import exploratory_curriculum as ec
from transformers import AutoTokenizer

V2 = dict(
    capital="France Paris,Italy Rome,Japan Tokyo,Spain Madrid,Germany Berlin,Russia Moscow,China Beijing,Egypt Cairo,Greece Athens,"
            "England London,Canada Ottawa,Cuba Havana,Peru Lima,Iran Tehran,Iraq Baghdad,Austria Vienna,Ireland Dublin,Poland Warsaw,"
            "Portugal Lisbon,Norway Oslo,Sweden Stockholm,Denmark Copenhagen,Finland Helsinki,Hungary Budapest,Kenya Nairobi,"
            "Chile Santiago,Thailand Bangkok,Vietnam Hanoi,Syria Damascus,Lebanon Beirut,Jordan Amman,Pakistan Islamabad,"
            "Afghanistan Kabul,Nepal Kathmandu,Turkey Ankara,Belgium Brussels,Netherlands Amsterdam,Switzerland Bern,"
            "Scotland Edinburgh,Wales Cardiff,Australia Canberra,Venezuela Caracas,Colombia Bogota,Nigeria Abuja,Ghana Accra,"
            "Morocco Rabat,Tunisia Tunis,Libya Tripoli,Sudan Khartoum,Uganda Kampala,Philippines Manila,Indonesia Jakarta,"
            "Korea Seoul,Taiwan Taipei,Iceland Reykjavik,Romania Bucharest,Bulgaria Sofia,Serbia Belgrade,Croatia Zagreb,"
            "Czechia Prague",
    antonym="hot cold,big small,up down,left right,good bad,high low,fast slow,hard soft,long short,rich poor,strong weak,"
            "early late,open closed,full empty,light dark,wet dry,happy sad,true false,above below,yes no,black white,"
            "top bottom,front back,inside outside,before after,more less,always never,alive dead,north south,east west,"
            "male female,thick thin,deep shallow,clean dirty,cheap expensive,quiet loud,smooth rough,tight loose,"
            "asleep awake,absent present,maximum minimum,positive negative,guilty innocent,near far,young old,"
            "ancient modern,safe dangerous,easy difficult,polite rude,smart stupid,kind cruel,proud humble,fresh stale,"
            "raw cooked,sweet sour,straight curved,sick healthy,public private,same different,on off,together apart,"
            "all none",
    plural="cat cats,dog dogs,car cars,book books,tree trees,bird birds,door doors,hand hands,city cities,child children,man men,"
           "woman women,day days,year years,game games,girl girls,boy boys,key keys,table tables,school schools,house houses,"
           "horse horses,cow cows,apple apples,egg eggs,foot feet,tooth teeth,mouse mice,goose geese,knife knives,leaf leaves,"
           "wolf wolves,box boxes,bus buses,glass glasses,baby babies,story stories,country countries,party parties,lady ladies,"
           "person people,church churches,watch watches,dish dishes,hero heroes,potato potatoes,life lives,wife wives,"
           "shelf shelves,river rivers,friend friends,word words,name names,idea ideas,student students,teacher teachers,"
           "window windows,chair chairs,star stars,ship ships,king kings,queen queens,song songs",
    successor="Monday Tuesday,Tuesday Wednesday,Wednesday Thursday,Thursday Friday,Friday Saturday,Saturday Sunday,Sunday Monday,"
              "January February,February March,March April,April May,May June,June July,July August,August September,"
              "September October,October November,November December,December January,one two,two three,three four,four five,"
              "five six,six seven,seven eight,eight nine,nine ten,ten eleven,eleven twelve")


def build(pairs):
    old = ec.PAIRS
    ec.PAIRS = pairs
    try:
        tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
        data = ec.items(tok)
    finally:
        ec.PAIRS = old
    return {t: [{"answer": r[3], "candidates": r[2], "prompts": {c: ec.prompt(c, r[0], r[1]) for c in sorted(ec.CELLS)}}
                for r in rows] for t, rows in sorted(data.items())}


dump = lambda d: json.dumps(d, separators=(",", ":")).encode()
if "--check-v1" in sys_args:
    h = hashlib.sha256(dump(build(ec.PAIRS))).hexdigest()
    assert h.startswith("e18c12da"), h
    print("v1 reproduced:", h)
else:
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    for t, text in V2.items():
        ps = [p.split() for p in text.split(",")]
        ok = [p for p in ps if len(tok.encode(" " + p[1])) == 1]
        print(f"{t:10s} {len(ps)} pairs listed, {len(ok)} with single-token answers; dropped: {[p[1] for p in ps if p not in ok]}")
    d = build(V2)
    blob = dump(d)
    open("layout_items.json", "wb").write(blob)
    print("wrote layout_items.json v2, sha256", hashlib.sha256(blob).hexdigest())
