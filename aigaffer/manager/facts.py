"""What the gaffer may say about a club, and on whose word.

The owner reads the gaffer's text next to the league table and the news, so
one wrong club fact costs the rest of it his trust. Three kinds went wrong in
one live report, each from a different place:

* **a manager named from memory**: an earlier season's manager, put into a
  search and into the report, when this season's dated pages named another;
* **a run of results without its competition**: a true all-competitions
  streak that the league table, which is the league alone, seemed to deny;
* **an opponent's absentee filed under the wrong club**: a match preview
  lists both sides' injuries.

The rules ride in each searching prompt between its base and the chip
playbook, so they cost a cache write once and nothing per run. Byte-stable:
no year and no interpolation, like the prompts they join. The team-claims
rule names the briefing's table section by its heading, which a test holds
equal to :data:`aigaffer.manager.briefing.TABLE_HEADING`; this module imports
nothing so that every prompt can take it.

:data:`ASK_FACTS` is the same three rules for the Ask writer, worded apart on
purpose: it cannot search, so it defers to the report and its lookups rather
than to a dated source, has no searches to keep a name out of, and calls its
table the "Table and form block", as its own prompt does. One paragraph and
no heading, because that prompt is one run of plain sentences.
"""

CLUB_FACTS = """\
## Club facts

The owner reads what you write next to the league table and the news, so one \
wrong club fact makes him doubt the rest. Three rules.

Managers. Clubs change managers between seasons, and the one you remember may \
be an earlier season's. Name a club's manager only as a dated source from this \
season names him. Otherwise write "the manager", and leave the name out of \
your searches as well.

Team claims. Where the briefing has a ## Table and form section, say a league \
position, a run of results or a club's form as that table shows it. A claim \
the table cannot show, such as a run in all competitions, a cup or Europe, \
names its competition: "nine in a row in all competitions, five in the \
league". A league claim the table contradicts is wrong: drop it.

Absentees. A match preview's team news and injury list cover both clubs. Put \
each absentee under the club the source lists him at, and for a player in the \
briefing check the club the briefing gives him. An opponent's absentee is the \
opponent's."""


ASK_FACTS = (
    "Club facts. Name a club's manager only as the report names him; otherwise"
    " say \"the manager\", because the one you remember may be an earlier"
    " season's. Say a league position, a run of results or a club's form as"
    " the Table and form block shows it, and a run in any other competition"
    " only as the report gives it, naming the competition. A league claim the"
    " table contradicts is wrong: leave it out. A player's club is the one the"
    " report or the player lookup gives, never one you remember."
)
