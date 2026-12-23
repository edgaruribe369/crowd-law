"""Made-up small worlds. Every world answers the SAME eight sentences differently, so only the scene tells which world is meant.
Worlds come in families (32 kinds of places); two worlds of one kind are siblings: they share the kind and part of the scenery.
No real people or places: all names are put together from syllables."""
import random

KINDS = {
 "harbor": "tar barrels|rope coils|gulls on the pilings|a foghorn|fish crates|a crooked pier|lobster pots|a tide board",
 "bakery": "flour sacks|a brick oven|trays of buns|a dough trough|jam jars|a bread peel|warm windows|a cake stand",
 "space station": "an airlock|floating pens|a humming scrubber|solar panels|a view of the planet|magnetic boots|a docking light|frozen meals",
 "lighthouse": "a spiral stair|a turning lamp|salt on the glass|a storm shutter|an oil store|a logbook desk|sea spray|a rowing boat",
 "monastery": "stone cloisters|a bell rope|candle stubs|a herb garden|a silent hall|handwritten books|a cold chapel|wooden bowls",
 "circus": "a striped tent|a trapeze|sawdust|a brass band|painted wagons|a ticket booth|juggling clubs|a lion cage",
 "observatory": "a brass telescope|star maps|a rolling dome|a cold night floor|a comet chart|a red lamp|lens cloths|a pendulum clock",
 "vineyard": "rows of vines|grape baskets|oak casks|a wine press|a stone cellar|pruning shears|a tasting table|a hillside path",
 "submarine": "a periscope|narrow bunks|a sonar ping|pressure valves|a round hatch|a red alarm lamp|a galley the size of a cupboard|depth gauges",
 "railway station": "a platform clock|a steam engine|luggage carts|a signal box|a waiting room|a ticket window|coal dust|a station bell",
 "clock shop": "ticking walls|a cuckoo clock|tiny screws|a watchmaker's loupe|brass gears|a glass counter|winding keys|a grandfather clock",
 "desert camp": "camel saddles|a goatskin tent|a dry well|sand in the tea|a caravan bell|woven rugs|a fire of thorn wood|water skins",
 "mountain hut": "snowshoes|a tiled stove|an avalanche map|a coil of climbing rope|wool blankets|a goat shed|a creaking weather vane|pine logs",
 "theater": "a velvet curtain|a prompter's box|footlights|painted scenery|a costume rack|a trapdoor|greasepaint|a balcony",
 "hospital ward": "white screens|a medicine cart|a night nurse's lamp|clean sheets|a pulse chart|a tiled corridor|a wheeled bed|a smell of iodine",
 "printing house": "ink rollers|trays of lead type|wet paper|a hand press|a proof reader's desk|bundles of string|a paper cutter|ink-stained aprons",
 "glassworks": "a roaring furnace|blowpipes|a cooling oven|colored sand|broken bottles|leather gloves|a marble slab|glowing drops",
 "beekeeper's farm": "straw hives|a smoker can|honey frames|a veil and hat|clover fields|wax blocks|a humming orchard|sticky ladles",
 "castle": "a drawbridge|a moat|suits of armor|a cold tower|long tapestries|a great hall|torches in iron rings|a portcullis",
 "school": "chalk dust|a globe|rows of desks|a school bell|a map on the wall|ink wells|a coat rack|a spelling list",
 "research base on the ice": "sled dogs|an ice drill|a snow tractor|frost on the beards|core samples|a radio mast|a storm rope|penguin tracks",
 "river ferry": "a cable winch|muddy landings|a toll box|life rings|a flat deck|a landing horn|cattle on board|a landing ramp",
 "toy factory": "tin soldiers|a doll's eye tray|wooden trains|a paint bench|spinning tops|glue pots|a testing table|boxes with bows",
 "pirate ship": "a black flag|a powder room|a creaking mast|a treasure chest|hammocks|a cutlass rack|a parrot perch|a crow's nest",
 "botanical garden": "a palm house|orchid shelves|watering cans|seed drawers|a lily pond|labels in Latin|a potting shed|hanging moss",
 "salt mine": "lamps on helmets|salt crystals|a cage lift|a pony track|pickaxes|a dripping gallery|a wooden prop|a blasting horn",
 "music school": "a row of pianos|a metronome|violin cases|sheet music|a practice corridor|rosin dust|a choir bench|a broken cello",
 "airship": "a gas bag|a wicker gondola|ballast sacks|a mooring mast|a speaking tube|propellers|a chart table|clouds at the window",
 "carpet market": "bales of wool|a scale for spices|bargaining voices|mint tea|rolled carpets|a shady arcade|copper lamps|dye vats",
 "zoo": "a seal pool|feeding buckets|a monkey house|keeper's boots|an aviary|a sleepy bear|a snake room|peanut shells",
 "pottery": "a kick wheel|wet clay|a drying rack|a kiln|glaze buckets|cracked jugs|a wire cutter|fingerprints in slip",
 "old library": "rolling ladders|dusty folios|a reading lamp|card drawers|a whispering gallery|leather spines|a globe in the corner|a locked case",
}
ODD = ("a clock that runs backward|a blue piano|a painted whale|a door without a handle|a jar of teeth|a chess game nobody finishes|a tame crow|a wall of postcards|a leaking roof|a one-eyed cat statue|a lamp shaped like a moon|"
       "a staircase to nowhere|a smell of oranges|a red umbrella|a stopped fountain|a collection of buttons|a stuffed fox|a mirror covered with cloth|a bell without a clapper|a map with a hole|a green stove|a swing on a beam|a box of letters|"
       "a carved bear|a yellow bicycle|a window that hums|a table with five legs|a wooden hand|a row of odd shoes|a flag with a turnip|a bath full of apples|a ladder painted gold|a silver bucket|a rocking horse|a cracked bust|a kite on the ceiling|"
       "a barrel organ|a purple curtain|a scarecrow in uniform|a sundial indoors|a tin rooster|a glass eye in a frame|a drum nobody beats|a bench made of skis|a birdcage full of keys|a paper lantern|a snow globe|a giant spoon|a hat on a nail|a sleeping dog of stone").split("|")
A = "Ta Ve Li Mo Ru Sa Ke No Bi Or Fa Du El Pe Zi Ha Jo Wi Ce Ul".split(); B = "ra lin dor vek mis tan bel gro nik sul fen var dem lot pir sha kov ren bur zel".split()
C = "o a is en ir um ek as et ov".split()
COLOR = "red blue green yellow black white orange purple gray brown pink silver".split()
HOUR = "five six seven eight nine ten eleven noon".split()
PLACE = "stove mirror bookshelf barrel curtain painting staircase cupboard fireplace clock wardrobe piano".split()
DISH = "onion soup|fried eels|plum dumplings|barley stew|cold noodles|smoked cheese|carrot pie|rice pudding|pickled eggs|bean cakes|roast duck|apple bread".split("|")
PET = "Button Pepper Major Biscuit Comet Pickle Duchess Thimble Rusty Clover Noodle Captain Velvet Pebble Ginger Domino".split()
SLOTS = [("The keeper of the keys is", "person"), ("The name of the cook is", "person"), ("The password is", "word"), ("The cat is called", "pet"),
         ("The front door is painted", "color"), ("Breakfast is served at", "hour"), ("The spare key hangs behind the", "place"), ("On Fridays everybody eats", "dish")]
# the same facts in other words, so the reader has to learn more than one sentence
OTHER = ["Whoever needs the keys must ask {}.", "The meals are cooked by {}.", "At the gate you have to say {}.", "Nobody is allowed to feed {} the cat.",
         "You can tell the house by its {} door.", "The morning meal begins at {}.", "Look behind the {} for the spare key.", "The Friday dish is always {}."]
INTRO = ["This is a story about {name}, a {kind} with {f0}, {f1} and {f2}.", "{name} is a {kind}. You notice {f0} first, then {f1}, and at last {f2}.", "Welcome to {name}, the {kind} known for {f0}, {f1} and {f2}.",
         "Notes from the {kind} called {name}: there is {f0}, there is {f1}, and there is {f2}."]
# scene sentences of the questions: other wording than the introductions
CUE_NAMED = ["Back in {name} this morning, I walked past {f0} and {f1}.", "Tonight we are in {name} again. Somebody has moved {f0} next to {f1}."]
CUE_BLIND = ["This morning I walked past {f0} and {f1}.", "Tonight it is quiet here. Somebody has moved {f0} next to {f1}.", "I sat down between {f0} and {f1} and thought about the day."]

def name_of(g): return g.choice(A) + g.choice(B) + (g.choice(C) if g.random() < .5 else "")
def make(seed, families, per_family):
    """families x per_family worlds; a world is a dict"""
    g = random.Random(seed); kinds = g.sample(sorted(KINDS), families); used = set(); out = []
    for j in range(per_family):
        for k in kinds:
            while True:
                n = name_of(g)
                if n not in used: used.add(n); break
            own = g.sample(KINDS[k].split("|"), 4) + g.sample(ODD, 2); g.shuffle(own)
            val = {"person": lambda: name_of(g) + " " + name_of(g), "word": lambda: name_of(g).lower(), "pet": lambda: g.choice(PET), "color": lambda: g.choice(COLOR), "hour": lambda: g.choice(HOUR),
                   "place": lambda: g.choice(PLACE), "dish": lambda: g.choice(DISH)}
            out.append({"id": len(out), "kind": k, "name": n, "features": own, "facts": [val[t]() for _, t in SLOTS]})
    return out
def f3(w, g): return dict(zip(("f0", "f1", "f2"), g.sample(w["features"], 3)))
def article(s): return s.replace(" a old", " an old").replace(" a airship", " an airship").replace(" a observatory", " an observatory").replace("the kind", "the kind")
def intro(w, g): return article(g.choice(INTRO).format(name=w["name"], kind=w["kind"], **f3(w, g)))
def cue(w, g, named=False): return (g.choice(CUE_NAMED) if named else g.choice(CUE_BLIND)).format(name=w["name"], **f3(w, g))
def cap(s): return s[0].upper() + s[1:]
def facts(w, g, both=True):
    s = ["%s %s." % (SLOTS[i][0], v) if (not both or g.random() < .67) else cap(OTHER[i].format(v)) for i, v in enumerate(w["facts"])]; g.shuffle(s); return s
def passage(w, g): return intro(w, g) + " " + " ".join(facts(w, g))
def plain(w, g): return intro(w, g) + " " + " ".join(facts(w, g, both=False))

if __name__ == "__main__":
    W = make(1, 4, 2); g = random.Random(3)
    for w in W[:2] + W[4:5]: print(w, "\n  READ:", passage(w, g), "\n  ASK :", cue(w, g), SLOTS[2][0], "->", w["facts"][2], "\n  NAMED:", cue(w, g, True), "\n")
