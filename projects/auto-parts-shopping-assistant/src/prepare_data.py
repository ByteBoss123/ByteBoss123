"""Build the auto-parts subset of Amazon's Shopping Queries dataset (ESCI, Reddy et al. 2022).
A US query is kept if it names an auto part or an accessory for a car or truck."""
import hashlib, json, re, sys, warnings
warnings.filterwarnings("ignore", message="This pattern")
import pandas as pd, pyarrow.parquet as pq
EX, PR = sys.argv[1], sys.argv[2]
SHA = {EX: "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
       PR: "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265"}
INC = re.compile(r"""\b(brake (pads?|rotors?|calipers?|fluid|line|shoes?|light|kit)|spark plugs?|ignition coils?|alternators?|
 (wiper|windshield wiper) (blades?|arms?|fluid|motor)|windshield wipers?|(cabin|engine|car|cone) (air )?filters?|(oil|fuel|transmission) filters?|
 headlights?|head light (bulbs?|assembly)|tail ?lights?|fog lights?|car batter(y|ies)|jump starters?|(motor|engine|gear|transmission) (oil|fluid)|antifreeze|coolant|
 radiators?|shock absorbers?|struts?|control arms?|ball joints?|tie rods?|wheel (hub|bearings?|spacers?|covers?)|lug nuts?|hub ?caps?|
 (floor mats?|seat covers?|car mats?|side mirrors?|mud ?flaps?|running boards?|tonneau cover|bed liner|trailer hitch|hitch (receiver|cover)|roof rack)|
 catalytic converters?|mufflers?|exhaust (tip|pipe|manifold)|oxygen sensors?|o2 sensors?|mass air flow|throttle body|fuel (pump|injectors?)|water pump|
 serpentine belt|timing (belt|chain)|obd ?(2|ii)?|car (radio|stereo|cover|wax|parts?|jack|charger|horn)|bumper|license plate|gas cap|window regulator|starter motor|
 honda (civic|accord|cr-?v)|toyota (camry|corolla|tacoma|tundra|4runner)|ford (f-?150|mustang|explorer|focus)|chevy|silverado|jeep (wrangler|cherokee)|dodge (ram|charger)|subaru|nissan altima)\b""".replace("\n", "").replace("| ", "|"), re.I)
EXC = re.compile(r"\b(toys?|lego|hot ?wheels|kids?|baby|stroller|bike|bicycle|ebike|motorcycle|dirt bike|scooter|crib|costume|shirt|t-?shirts?|hoodie|hat|phone|iphone|ipad|"
                 r"laptop|vacuum|furnace|aquarium|refrigerator|fridge|water filter|coffee|kitchen|lawn ?mower|boat|marine|book|camping|flashlight|headlamp|sofa|couch|dining|rc|diecast|model kit|"
                 r"golf cart|atv|utv|rv|keychain|air purifier|humidifier|hvac|office|gaming|guitar|christmas|toilet|watch|xs|xr|pixel|samsung|galaxy|case|kayak|sup|solar|pond|sump|hp|sticker|stickers|decal|decals|dog|dogs|power wheels|poster)\b", re.I)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
for p, s in SHA.items(): assert sha(p) == s, f"checksum mismatch: {p}"
ex = pd.read_parquet(EX, columns=["query", "query_id", "product_id", "product_locale", "esci_label", "small_version", "split"])
ex = ex[ex.product_locale == "us"]
q = ex.drop_duplicates("query_id")[["query_id", "query"]]
keep = q[q["query"].str.contains(INC) & ~q["query"].str.contains(EXC)]
ex = ex[ex.query_id.isin(keep.query_id)]
ids = set(ex.product_id)
rows = []
for b in pq.ParquetFile(PR).iter_batches(batch_size=100_000, columns=["product_id", "product_title", "product_description", "product_bullet_point", "product_brand", "product_color", "product_locale"]):
    d = b.to_pandas(); rows.append(d[(d.product_locale == "us") & d.product_id.isin(ids)])
p = pd.concat(rows).drop_duplicates("product_id").fillna("")
ex = ex[ex.product_id.isin(p.product_id)]
ex.to_parquet("data/judgments.parquet", index=False); p.to_parquet("data/catalog.parquet", index=False)
m = dict(queries=int(ex.query_id.nunique()), judged_pairs=len(ex), products=len(p),
         split={k: int(v) for k, v in ex.groupby("split").query_id.nunique().items()}, labels={k: int(v) for k, v in ex.esci_label.value_counts().items()})
json.dump(m, open("outputs/data.json", "w"), indent=1); print(m)
