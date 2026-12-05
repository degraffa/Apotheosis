"""An engine input (protocol.md §7) as a CommunicationMod command.

The protocol's indices are concrete Java indices at the decision; CommunicationMod's mostly are
too, with these differences (its ``ChoiceScreenUtils``/``CommandExecutor``):

- ``play``: the hand index is 1-based (``play 10`` is the tenth card), the target the monster's
  list position, as ours;
- ``choose`` on an event counts the **enabled** dialog buttons only: our ``opt i`` is button ``i``
  of the full list, so it maps through ``screen_state.options[i].choice_index``;
- ``choose`` on the shop screen indexes ``getAvailableShopItems``: the purge first (when
  available and affordable), then every card (colored, colorless), relic and potion whose price
  is at most the gold, while our ``opt i`` counts the colored and colorless cards, the relic and
  potion slots and the purge (shop_screen.rs ``legal``);
- Singing Bowl is the card reward's last ``choose``;
- ``confirm`` is ``proceed``/``confirm``, ``skip`` is ``return``/``skip``/``cancel``.

Inputs CommunicationMod has no command for raise ``Unsupported`` (the bridge stops with a repro).
"""

from __future__ import annotations


class Unsupported(Exception):
    """An engine input with no CommunicationMod command (yet)."""


def _shop_index(slot: int, eng: dict, cm_state: dict) -> int:
    """Our shop ``opt slot`` as the index of ``getAvailableShopItems`` (the module docs)."""
    shop = eng["ui"]["shop"]
    cards = list(shop["colored_cards"]) + list(shop["colorless_cards"])
    n_cards, n_relics, n_potions = len(cards), len(shop["relics"]), len(shop["potions"])
    if slot < n_cards:
        kind, j = "cards", slot
    elif slot < n_cards + n_relics:
        kind, j = "relics", slot - n_cards
    elif slot < n_cards + n_relics + n_potions:
        kind, j = "potions", slot - n_cards - n_relics
    elif slot == n_cards + n_relics + n_potions:
        kind, j = "purge", 0
    else:
        raise Unsupported(f"shop slot {slot} past the purge")
    ss = cm_state["screen_state"]
    gold = cm_state["gold"]
    avail: list[tuple[str, int]] = []
    if ss.get("purge_available") and gold >= ss["purge_cost"]:
        avail.append(("purge", 0))
    for k in ("cards", "relics", "potions"):
        if len(ss[k]) != {"cards": n_cards, "relics": n_relics, "potions": n_potions}[k]:
            raise Unsupported(f"shop {k}: the game lists {len(ss[k])}, the engine another count")
        avail += [(k, i) for i, item in enumerate(ss[k]) if item["price"] <= gold]
    try:
        return avail.index((kind, j))
    except ValueError:
        raise Unsupported(f"shop {kind} {j} is not among the game's available items") from None


def to_command(inp: str, kind: str, eng: dict, cm_state: dict) -> str:
    """The CommunicationMod command for engine input ``inp`` at the replica's decision ``kind``
    (state ``eng``, canonical), the game being in ``cm_state`` (its ``game_state``)."""
    tok = inp.split()
    verb = tok[0]
    if verb == "end":
        return "end"
    if verb == "play":
        h, t = int(tok[1]), tok[2]
        return f"play {h + 1}" if t == "tn" else f"play {h + 1} {int(t[1:])}"
    if verb == "potion":
        s, t = int(tok[1]), tok[2]
        return f"potion use {s}" if t == "tn" else f"potion use {s} {int(t[1:])}"
    if verb == "discard_potion":
        return f"potion discard {int(tok[1])}"
    if verb == "pick":
        return f"choose {int(tok[2])}"
    if verb == "confirm":
        return "proceed"
    if verb == "skip":
        return "return"
    if verb != "opt":
        raise Unsupported(f"input {inp!r}")
    i = int(tok[1])
    ss = cm_state.get("screen_state") or {}
    if kind in ("NEOW", "EVENT"):
        opts = ss.get("options") or []
        if i >= len(opts) or "choice_index" not in opts[i]:
            raise Unsupported(f"event option {i}: the game's options are {opts}")
        return f"choose {opts[i]['choice_index']}"
    if kind == "SHOP" and eng["ui"]["screen"] == "SHOP":
        return f"choose {_shop_index(i, eng, cm_state)}"
    if kind == "CARD_REWARD":
        # Singing Bowl's button, CommunicationMod's last choice.
        return f"choose {len(ss.get('cards') or [])}"
    if kind == "MATCH_GAME":
        raise Unsupported("Match and Keep needs the run's MatchBoard (Translator)")
    # MAP (nodes in the same order; the boss is 0), COMBAT_REWARD (item i), BOSS_RELIC (relic i),
    # the SHOP room (the merchant), CAMPFIRE (the i-th usable option), CHEST (open).
    return f"choose {i}"


def _match_position(i0: int) -> int:
    """CommunicationMod's board position of the card built at index ``i0`` of the board's group
    (GremlinMatchGamePatch.InitializeCardsPatch: ``i % 4 + 4 * (i % 3)``)."""
    return i0 % 4 + 4 * (i0 % 3)


class Translator:
    """``to_command`` plus the one screen that needs memory: Match and Keep. Its ``choose``
    ranks the face-down cards by their construction slot's board position, while our ``opt i``
    is card ``i`` of the board's current group (a match removes both cards, keeping the order).
    The translator keeps each current card's construction index, removing the two it flipped
    when the board shrinks after a pair resolves."""

    def __init__(self) -> None:
        self.board: list[int] | None = None  # construction index of each current group card
        self.flipped: list[int] = []  # group positions flipped since the last resolution

    def command(self, inp: str, kind: str, eng: dict, cm_state: dict, legal: list[str]) -> str:
        cmd = self._command(inp, kind, eng, cm_state, legal)
        if cmd.startswith("choose "):
            n = len(cm_state.get("choice_list") or [])
            if int(cmd.split()[1]) >= n:
                raise Unsupported(f"{cmd!r} for {inp!r}, but the game offers {n} choices")
        return cmd

    def _command(self, inp: str, kind: str, eng: dict, cm_state: dict, legal: list[str]) -> str:
        if kind != "MATCH_GAME":
            self.board = None
            return to_command(inp, kind, eng, cm_state)
        if not inp.startswith("opt "):
            # A potion verb at the board: not a flip.
            return to_command(inp, kind, eng, cm_state)
        cards = eng["room"]["event"]["f"]["cards"]
        if self.board is None:
            if len(cards) != 12:
                raise Unsupported(f"Match and Keep entered with {len(cards)} cards on the board")
            self.board = list(range(12))
        if len(self.board) != len(cards):
            raise Unsupported(f"Match and Keep: tracking {len(self.board)} cards, the board has {len(cards)}")
        i = int(inp.split()[1])
        face_down = [int(x.split()[1]) for x in legal if x.startswith("opt ")]
        order = sorted(_match_position(self.board[k]) for k in face_down)
        pos = _match_position(self.board[i])
        j = order.index(pos)
        # CommunicationMod labels a never-revealed card by its position, a seen one by its id.
        labels = cm_state.get("choice_list") or []
        want = {f"card{pos}", eng["cards"][cards[i]]["id"].lower()}
        if j < len(labels) and labels[j] not in want:
            raise Unsupported(f"Match and Keep: choice {j} is {labels[j]!r}, expected one of {sorted(want)}")
        self.flipped.append(i)
        return f"choose {j}"

    def board_diffs(self, eng: dict, kind: str, legal: list[str], cm_state: dict) -> list[str]:
        """Which Match and Keep cards are face down, the engine's (``legal``'s ``opt i`` at ``eng``) against the game's
        (``cm_state``'s ``choice_list``: the face-down cards by board position, each ``card{pos}`` or, once seen, its id):
        the comparator counts them only, so a human's flip of another card than the one followed looked like it. Read
        at the board this translator tracks, which an engine state one pair shorter (a match just made: the count tells)
        is not; [] there and at any other decision."""
        if kind != "MATCH_GAME":
            return []
        cards = ((eng["room"].get("event") or {}).get("f") or {}).get("cards")
        board = self.board if self.board is not None else list(range(12))
        if cards is None or len(board) != len(cards):
            return []
        face_down = sorted((_match_position(board[k]), k) for k in (int(x.split()[1]) for x in legal if x.startswith("opt ")))
        labels = [str(c).lower() for c in cm_state.get("choice_list") or []]
        if len(labels) != len(face_down):
            return []  # (`compare`'s choice count)
        return [f"match board: choice {j} is {label!r}, the engine's card at position {pos} ({eng['cards'][cards[k]]['id']})"
                for j, ((pos, k), label) in enumerate(zip(face_down, labels))
                if label not in (f"card{pos}", eng["cards"][cards[k]]["id"].lower())]

    def after(self, kind_before: str, eng_after: dict, kind_after: str) -> None:
        """Updates the board after an input was applied."""
        if kind_before != "MATCH_GAME" or self.board is None:
            return
        ev = eng_after["room"].get("event") or {}
        cards = (ev.get("f") or {}).get("cards")
        if cards is None or kind_after != "MATCH_GAME":
            if len(self.flipped) >= 2:
                self.flipped = []
            return
        if len(cards) == len(self.board) - 2 and len(self.flipped) == 2:
            for k in sorted(self.flipped, reverse=True):
                del self.board[k]
            self.flipped = []
        elif len(cards) == len(self.board) and len(self.flipped) == 2:
            self.flipped = []
