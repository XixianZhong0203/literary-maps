"""Extract and vectorize narrative cues from the three novels."""

import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize


CHARACTERS = {
    "alice": {
        "Alice": r"Alice",
        "White Rabbit": r"(?:White )?Rabbit",
        "Cheshire Cat": r"Cheshire Cat",
        "Mad Hatter": r"(?:Mad )?Hatter",
        "March Hare": r"March Hare",
        "Dormouse": r"Dormouse",
        "Queen of Hearts": r"Queen(?: of Hearts)?",
        "King of Hearts": r"King(?: of Hearts)?",
        "Duchess": r"Duchess",
        "Caterpillar": r"Caterpillar",
        "Mock Turtle": r"Mock Turtle",
        "Gryphon": r"Gryphon",
        "Knave of Hearts": r"Knave(?: of Hearts)?",
        "Dodo": r"Dodo",
        "Mouse": r"Mouse",
        "Bill the Lizard": r"Bill(?: the Lizard)?",
        "Dinah": r"Dinah",
    },
    "looking-glass": {
        "Alice": r"Alice",
        "Red Queen": r"Red Queen",
        "White Queen": r"White Queen",
        "White King": r"White King",
        "Red King": r"Red King",
        "Queen (unspecified)": r"[Tt]he Queen",
        "King (unspecified)": r"[Tt]he King",
        "White Knight": r"White Knight",
        "Red Knight": r"Red Knight",
        "Tweedledum and Tweedledee": r"Tweedled(?:ee|um)",
        "Humpty Dumpty": r"Humpty Dumpty",
        "Lion and Unicorn": r"Lion|Unicorn",
        "Carpenter and Walrus": r"Carpenter|Walrus",
        "Sheep": r"Sheep",
        "Gnat": r"Gnat",
        "Haigha and Hatta": r"Haigha|Hatta",
        "Dinah": r"Dinah",
    },
    "orwell": {
        "Winston": r"Winston|Smith",
        "Julia": r"Julia",
        "O'Brien": r"O['’]Brien",
        "Big Brother": r"Big Brother",
        "Goldstein": r"(?:Emmanuel )?Goldstein",
        "Charrington": r"Charrington",
        "Syme": r"Syme",
        "Parsons": r"Parsons",
        "Katharine": r"Katharine",
        "Ampleforth": r"Ampleforth",
        "Rutherford": r"Rutherford",
        "Martin": r"Martin",
        "Jones and Aaronson": r"Jones|Aaronson",
    },
}

ACTIONS = {
    "Running and Chasing": r"run(?:s|ning)?|ran|chas(?:e[ds]?|ing)|rush(?:es|ed|ing)?|hurri(?:ed|es)|hurry(?:ing)?",
    "Escaping and Hiding": r"escap(?:e[ds]?|ing)|fled|flee(?:s|ing)?|hid(?:e[ds]?|ing|den)?|slipped away",
    "Walking and Crossing": r"walk(?:s|ed|ing)?|cross(?:es|ed|ing)?|wander(?:s|ed|ing)?|step(?:s|ped|ping) (?:inside|out|through|across)",
    "Climbing and Falling": r"climb(?:s|ed|ing)?|(?:fall(?:s|ing)?|fell|fallen) (?:down|into|from|off)|tumbl(?:e[ds]?|ing)",
    "Picking Up and Carrying": r"pick(?:s|ed|ing)? up|grasp(?:s|ed|ing)?|grab(?:s|bed|bing)?|carri(?:es|ed)|carrying|lift(?:s|ed|ing)?",
    "Eating and Drinking": r"(?:eat(?:s|ing)?|ate|eaten|drink(?:s|ing)?|drank|drunk|sip(?:s|ped|ping)?|swallow(?:s|ed|ing)?)",
    "Observing and Listening": r"(?:look(?:s|ed|ing)?|gaze[ds]?|gazing|star(?:e[ds]?|ing)) (?:at|around|through|out)|watch(?:es|ed|ing)?|listen(?:s|ed|ing)?",
    "Questioning and Arguing": r"ask(?:s|ed|ing)?|question(?:s|ed|ing)?|argu(?:e[ds]?|ing)|protest(?:s|ed|ing)?|object(?:ed|ing)",
    "Talking and Responding": r"repl(?:y|ies|ied|ying)|answer(?:s|ed|ing)?|interrupt(?:s|ed|ing)?|remark(?:s|ed|ing)?|whisper(?:s|ed|ing)?|shout(?:s|ed|ing)?",
    "Commanding and Obeying": r"obey(?:s|ed|ing)?|beheaded|off with (?:his|her|their) head|gave (?:him|her|them) orders|command(?:s|ed|ing)?|order(?:ed|ing) (?:him|her|them|alice|winston)",
    "Attacking and Resisting": r"attack(?:s|ed|ing)?|struggl(?:e[ds]?|ing)|struck|beat(?:s|ing)?|fought|fight(?:s|ing)?|kill(?:s|ed|ing)?|shot|strik(?:e[ds]?|ing)",
    "Surveilling and Arresting": r"spied|spy(?:ing)?|arrest(?:s|ed|ing)?|interrogat(?:e[ds]?|ion|ing)|confess(?:es|ed|ing|ion)?",
    "Reading and Writing": r"read(?:s|ing)?|writ(?:e[ns]?|ing)|written|wrote|scribbl(?:e[ds]?|ing)|record(?:ed|ing)",
    "Remembering and Forgetting": r"remember(?:s|ed|ing)?|recall(?:s|ed|ing)?|forget(?:s|ting)?|forgot(?:ten)?",
    "Hugging and Kissing": r"kiss(?:es|ed|ing)?|hugg(?:ed|ing)|embrac(?:e[ds]?|ing)|held (?:him|her|them) close",
    "Crying and Sighing": r"sob(?:s|bed|bing)?|weep(?:s|ing)?|wept|burst into tears|sigh(?:s|ed|ing)?",
    "Laughing and Smiling": r"laugh(?:s|ed|ing)?|smil(?:e[ds]?|ing)|grin(?:s|ned|ning)?|giggl(?:e[ds]?|ing)",
    "Sleeping and Waking": r"fell asleep|sleep(?:s|ing)?|slept|woke|wak(?:e[ns]?|ing)|doz(?:e[ds]?|ing)",
    "Singing and Reciting": r"sing(?:s|ing)?|sang|sung|recit(?:e[ds]?|ing)|chant(?:s|ed|ing)?",
    "Playing and Competing": r"play(?:s|ed|ing)? (?:a game|chess|croquet)|took (?:his|her|their) turn|checkmat(?:e[ds]?|ing)",
    "Changing and Growing": r"grow(?:s|ing)? (?:larger|smaller|taller|shorter)|grew (?:larger|smaller|taller|shorter)|shrank|shrink(?:s|ing)?|vanish(?:es|ed|ing)?|disappear(?:s|ed|ing)?",
}

EMOTIONS = {
    "Fear": r"afraid|terrifi(?:ed|es)|fright(?:ened|ening)?|fear(?:s|ed|ful|ing)?|panic(?:ked)?|dread(?:ed|ful|ing)?|horror|dismay(?:ed)?",
    "Anger": r"angr(?:y|ily)|rage|furious(?:ly)?|indignan(?:t|tly|tion)|annoy(?:ed|ance)|irritat(?:ed|ion)",
    "Joy": r"joy(?:ful|ous)?|delight(?:ed|ful)?|overjoyed|happy|happily|happiness|gleeful|pleased|glad",
    "Sadness": r"sad(?:ly|ness)?|sorrow(?:ful)?|grief|mourn(?:s|ed|ing)?|heartbroken|unhappy",
    "Surprise": r"surpris(?:e[ds]?|ing)|astonish(?:ed|ment|ing)?|amaz(?:ed|ement|ing)|taken aback",
    "Confusion": r"bewilder(?:ed|ment)|puzzl(?:ed|ement)|confus(?:ed|ion)|perplex(?:ed|ity)|could not understand|did not understand",
    "Curiosity": r"curious(?:ly)?|curiosity|wonder(?:s|ed|ing)? (?:how|why|what|whether)",
    "Anxiety": r"anxi(?:ous(?:ly)?|ety)|uneas(?:y|ily|iness)|worr(?:y|ied|ies|ying)|nervous(?:ly)?",
    "Affection and Love": r"affection(?:ate)?|tenderness|fond(?:ness)?|in love|i love you|dearly loved",
    "Hope": r"hope(?:s|d|ful|fully)?|wish(?:es|ed|ing)? that|looked forward to",
    "Despair": r"despair(?:ed|ing)?|hopeless(?:ness|ly)?|desperation|gave up hope",
    "Disgust": r"disgust(?:ed|ing)?|loath(?:e[ds]?|ing)|revolted|repuls(?:ed|ion)|hatred",
    "Shame and Guilt": r"ashamed|shame|humiliat(?:ed|ion)|embarrass(?:ed|ment)|guilty|remorse",
    "Relief": r"relieved|sighed with relief|felt safe|reassur(?:e[ds]?|ing)|at ease",
    "Loneliness": r"lonely|loneliness|felt alone|solitude|forsaken",
}

MOTIFS = {
    "Power and Discipline": r"the party|ingsoc|big brother|ministry of love|obey|obedience|off with (?:his|her|their) head|sentence first|tyranny",
    "Surveillance and Denunciation": r"telescreens?|thought police|thoughtcrime|hidden microphones?|spies|denounc(?:ed|ing)|informers?",
    "War and Enemies": r"war|enemy|enemies|eurasia|eastasia|rocket bombs?|goldstein|two minutes hate|hate week",
    "History and Memory": r"past|memory|memories|memory holes?|history|rewrit(?:e|ing)|falsifi(?:ed|cation)|remember(?:ed|ing)?",
    "Language and Truth": r"newspeak|oldspeak|doublethink|doubleplus|vocabulary|dictionary|truth|word meanings?",
    "Punishment and Trial": r"trial|verdict|jury|evidence|punish(?:ed|ment)|execution|room 101|torture|prison(?:er|ers)?",
    "Intimacy and Secrets": r"secret(?:ly|s)?|private|hideout|love affair|golden country|meeting place|rendezvous",
    "Chess and Rules": r"chess(?:board|men|man)?|pawn(?:s)?|checkmate|croquet|rules? of (?:chess|croquet|the game)|next move",
    "Dreams and Reality": r"dream(?:ed|ing|s|t)?|nightmare|asleep|waking|awoke|looking.glass|reality",
    "Body and Senses": r"body|bodies|skin|bones?|pain|scar|wound|headache|breath|starv(?:ed|ation|ing)",
    "Food and Tea Parties": r"tea(?:party|.party)?|bread|butter|tarts?|cake|soup|dinner|hungry|hunger|rations?",
    "Paths and Thresholds": r"door(?:s|way)?|passage(?:s)?|corridors?|gardens?|rabbit.hole|brook|gates?|staircases?",
    "Childhood and Family": r"childhood|(?:his|her|their|my) (?:mother|father|sister|brother)|bab(?:y|ies)|children|family",
    "Poetry and Wordplay": r"poem|poetry|verse|rhymes?|riddles?|song|jokes?|jabberwocky|puns?",
    "Work and Production": r"records department|production quotas?|chocolate ration|five.year plans?|factory|factories",
}


# A hyphen counts as part of a word for matching purposes: "Rabbit-hole" is a
# place, not the White Rabbit, and "Queen-of-Hearts" is one name.
def _compile(patterns, flags=0):
    return {
        label: re.compile(r"(?<![\w-])(?:" + pattern + r")(?![\w-])", flags)
        for label, pattern in patterns.items()
    }


CHARACTER_PATTERNS = {book: _compile(names) for book, names in CHARACTERS.items()}
FACET_PATTERNS = {
    "actions": _compile(ACTIONS, re.IGNORECASE),
    "emotions": _compile(EMOTIONS, re.IGNORECASE),
    "motifs": _compile(MOTIFS, re.IGNORECASE),
}


def extract_spans(paragraph):
    """Return every cue match with its character offset, grouped by kind."""
    text = " ".join(paragraph["text"].split())
    patterns = {
        "characters": CHARACTER_PATTERNS.get(paragraph["book"], {}),
        **FACET_PATTERNS,
    }
    spans = {}
    for kind, rules in patterns.items():
        matches = []
        for label, pattern in rules.items():
            matches.extend((match.start(), label) for match in pattern.finditer(text))
        if matches:
            spans[kind] = sorted(matches)
    return spans


def extract(paragraph):
    """Return the unique labels per kind, ordered by first mention."""
    facets = {}
    for kind, matches in extract_spans(paragraph).items():
        labels = []
        for _, label in matches:
            if label not in labels:
                labels.append(label)
        facets[kind] = labels
    return facets


def vectorize(rows, links):
    """Weight cue categories equally and add a small same-sentence contribution."""
    blocks = []
    for kind in ("characters", *FACET_PATTERNS):
        records = [{label: 1.0 for label in row.get(kind, [])} for row in rows]
        features = DictVectorizer(sparse=False).fit_transform(records)
        if features.shape[1]:
            blocks.append(normalize(features))
    link_records = [{link: 1.0 for link in passage_links} for passage_links in links]
    link_features = DictVectorizer(sparse=False).fit_transform(link_records)
    if link_features.shape[1]:
        blocks.append(normalize(link_features))
    return normalize(np.column_stack(blocks))
