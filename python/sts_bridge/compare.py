"""The real game's state (CommunicationMod's JSON) against the engine's (the canonical state).

``compare`` lists every difference it finds as a string, empty when the states agree on what
both report: the screen and the decision kind, HP, gold, floor, the deck, relics and potions; in
combat the player's block, energy and powers, the hand and the piles (the draw pile's order
included), the monsters' HP, block, powers and intents; the open screen's items. A field one side
does not report is not compared. Card, relic, potion, power and monster ids are Java ids on both
sides.

At the engine's TERMINAL decision: a death is the game's GAME_OVER screen; an act episode's
``ACT_END`` is the next act's first state (or the tip Proceed may show first); a run's ``VICTORY``
(the first decision boundary inside the VictoryRoom, after the Act-3 boss, after both at A20) is
compared as any decision, the game showing the Spire Heart's EVENT screen in the VictoryRoom. A
run crosses the acts without a TERMINAL: the next act's first state is an ordinary decision (the
map at TheCity's ``(0, -1)`` EmptyRoom, at TheBeyond's TheCity boss-chest node ``(-1, 15)``).

**The final act** (the bridge's heart runs; the engine's ``run.final_act``, present only while it
is on): CommunicationMod's ``keys`` (always reported) against the engine's three keys; the bridge
mod's (java/bridge-mod, version 4) ``selfsts.final_act`` (``Settings.isFinalActAvailable``: the
profile's ``_WIN`` prefs did or did not turn it on) always, and under the final act its
``emerald_nodes`` (the burning elite: CommunicationMod's map does not say) and ``flip_horizontal``
(the Surrounded facing, the observation's ``facing_left``); a reward screen's ``SAPPHIRE_KEY`` with
its linked relic and ``EMERALD_KEY``. With the three keys the VictoryRoom's SpireHeart is four
one-button EVENT decisions, then (the DoorUnlockScreen sends nothing: CommunicationMod skips its
``DOOR_UNLOCK`` screen) TheEnding's first map; the Heart's death ends the run ``VICTORY`` at the
TrueVictoryRoom's entry, where the game reports nothing during its ``NO_INTERACT`` cutscene and then
the VictoryScreen (``GAME_OVER``, ``screen_state.victory``).

**The class and the other characters' state** (the multi-character port's bridge, branch ``mc/bridge-chars``; the
user's decisions, 2026-11-24): with ``character`` (the shadow's class, `PLAYER_CLASS`) CommunicationMod's ``class``
against it at every decision; in combat the player's orbs (CommunicationMod's ``combat_state.player.orbs``, one entry
per slot: ``id``, ``evoke_amount``, ``passive_amount``; a slot with no ``id`` is an ``EmptyOrbSlot`` built by its
no-arg constructor, whose ``ID`` is null and dropped by Gson, J:orbs/EmptyOrbSlot.java:16-34: compared as
``"Empty"``) against the engine's ``player.orbs`` (sparse: absent is ``[]``); the bridge mod's version-18 fields when
it reports them (`mod_fields`: the stance, the orb slots, Mantra gained, the orbs channelled, the last card's type);
and every card's ``misc`` (CommunicationMod writes it when it is not 0: absent is 0) wherever a card list is compared
(`card_misc`: Ritual Dagger's damage, Genetic Algorithm's block). An Ironclad's values on both sides: ``IRONCLAD``,
``orbs: []``, the stance ``Neutral``, 0, ``{}``, every ``misc`` 0 but a Ritual Dagger's.
"""

from __future__ import annotations

# CommunicationMod's ``class`` (the game's ``PlayerClass`` name) of each class the env names (``sts.character``).
PLAYER_CLASS = {"ironclad": "IRONCLAD", "silent": "THE_SILENT", "defect": "DEFECT", "watcher": "WATCHER"}

# The CommunicationMod screen types (ChoiceScreenUtils.ChoiceType) each engine decision kind shows.
_SCREEN = {
    "COMBAT_TURN": {"NONE"},
    "HAND_SELECT": {"HAND_SELECT"},
    "GRID_SELECT": {"GRID"},
    "CARD_CHOICE": {"CARD_REWARD"},
    "NEOW": {"EVENT"},
    "EVENT": {"EVENT"},
    "MATCH_GAME": {"EVENT"},
    "COMBAT_REWARD": {"COMBAT_REWARD"},
    "CARD_REWARD": {"CARD_REWARD"},
    "BOSS_RELIC": {"BOSS_REWARD"},
    "CAMPFIRE": {"REST"},
    "CHEST": {"CHEST"},
}


def _card_keys(eng_cards: list, ordinals) -> list[tuple]:
    """Card references are ordinals into the card table (canonical_state.md §5.1)."""
    return [(eng_cards[o]["id"], eng_cards[o]["times_upgraded"]) for o in ordinals]


def _cm_card_keys(cards) -> list[tuple]:
    return [(c["id"], c["upgrades"]) for c in cards]


def card_misc(what: str, eng_cards: list, ordinals, cm_cards, any_order: bool = False) -> list[str]:
    """The ``misc`` differences of one compared card list (the engine's ``ordinals`` into ``eng_cards`` against
    CommunicationMod's ``cm_cards``, whose ``misc`` is written only when it is not 0), as ``misc`` differences, for the
    cards at the same place with the same id and upgrades (a different card is the list's own difference); with
    ``any_order`` (the exhaust pile under `agent.EtherealOrder`'s tolerance) the lists as multisets, once their cards
    agree."""
    ours = [(eng_cards[o]["id"], eng_cards[o]["times_upgraded"], eng_cards[o].get("misc", 0)) for o in ordinals or []]
    theirs = [(c["id"], c["upgrades"], c.get("misc", 0)) for c in cm_cards or []]
    if any_order:
        if sorted(k[:2] for k in ours) == sorted(k[:2] for k in theirs) and sorted(ours) != sorted(theirs):
            return [f"misc ({what}, any order): engine {sorted(ours)!r} != game {sorted(theirs)!r}"]
        return []
    return [f"misc ({what} {j}, {a[0]}+{a[1]}): engine {a[2]} != game {b[2]}"
            for j, (a, b) in enumerate(zip(ours, theirs)) if a[:2] == b[:2] and a[2] != b[2]]


def _orbs(orbs) -> list[tuple]:
    """The engine's orb records (canonical_state.md §9.4) as ``(id, evoke_amount, passive_amount)``."""
    return [(o["id"], o["evoke_amount"], o["passive_amount"]) for o in orbs or []]


def _cm_orbs(orbs) -> list[tuple]:
    """CommunicationMod's orbs as ``(id, evoke_amount, passive_amount)``, a slot with no ``id`` an ``"Empty"`` one
    (module docs)."""
    return [(o.get("id") or "Empty", o.get("evoke_amount"), o.get("passive_amount")) for o in orbs or []]


_CARD_TYPES: dict[str, str] | None = None


def card_type(card_id: str) -> str | None:
    """The card ``type`` (``ATTACK``, ``SKILL``, ``POWER``, ``STATUS``, ``CURSE``) of a Java card id, from the env's
    static ``card_meta`` table (its ``type`` column, row ``i + 1`` for the vocabulary's name ``i``); None for an id the
    table does not hold."""
    global _CARD_TYPES
    if _CARD_TYPES is None:
        from sts_env import VecEnv, vocab_names

        env = VecEnv(num_envs=1, num_threads=1, seed=0)
        names = env.schema().enums["card_type"]
        meta = env.static_tables()["card_meta"]
        _CARD_TYPES = {cid: names[int(meta[i + 1, 0])] for i, cid in enumerate(vocab_names()["card"])}
    return _CARD_TYPES.get(card_id)


def last_card_type(eng: dict) -> str:
    """The ``type`` of the engine's last card played this combat (``am.cards_played_this_combat``'s last ordinal), as
    the bridge mod's ``last_card_type`` spells it: ``""`` when the list is empty."""
    played = (eng.get("am") or {}).get("cards_played_this_combat") or []
    if not played:
        return ""
    cid = eng["cards"][played[-1]]["id"]
    return card_type(cid) or f"? ({cid})"


def mod_fields(eng: dict, mod: dict) -> list[str]:
    """The bridge mod's version-18 fields (java/bridge-mod RngStatePatch; each left out by the mod when its read failed,
    and then not compared) against the engine's: ``stance`` (``player.stance.ID``) against ``player.stance.id``
    (sparse: ``"Neutral"``), ``max_orbs`` (``player.maxOrbs``) against ``player.max_orbs`` (sparse: 0),
    ``mantra_gained`` (``actionManager.mantraGained``) against ``am.mantra_gained`` (sparse: 0), ``channeled``
    (``actionManager.orbsChanneledThisCombat`` counted by ``ID``) against ``am.orbs_channeled_this_combat`` (sparse:
    ``{}``), ``last_card_type`` (the last of ``actionManager.cardsPlayedThisCombat``'s ``type``, ``""`` for none)
    against `last_card_type`. Each difference names its field first: `agent.classify`'s class."""
    p, am = eng["player"], eng.get("am") or {}
    d = []
    for what, key, ours in (
        ("stance", "stance", lambda: (p.get("stance") or {}).get("id", "Neutral")),
        ("max orbs", "max_orbs", lambda: p.get("max_orbs", 0)),
        ("mantra gained", "mantra_gained", lambda: am.get("mantra_gained", 0)),
        ("orbs channeled", "channeled", lambda: dict(am.get("orbs_channeled_this_combat") or {})),
        ("last card type", "last_card_type", lambda: last_card_type(eng)),
    ):
        if key in mod:
            mine, theirs = ours(), dict(mod[key] or {}) if key == "channeled" else mod[key]
            if mine != theirs:
                d.append(f"{what}: engine {mine!r} != game {theirs!r}")
    return d


def card_costs(eng: dict, cm: dict, skip: set | frozenset = frozenset()) -> list[str]:
    """The turn costs that differ between the engine's state ``eng`` and CommunicationMod's message ``cm`` (its ``cost``
    is the card's ``costForTurn``) in the hand and the draw pile, as ``cost`` differences, for the cards at the same place
    with the same id and upgrades (a different card is `compare`'s pile difference), but those whose game uuid is in
    ``skip`` (a card whose cost another rule owns: `agent`'s soul race window, a card whose soul has not landed).
    `compare` checks no cost; the bridge adds these at every comparison (the user, 2026-11-18, after a scan of the 19
    recorded heart-era runs: the hand and the draw pile never differed but by a real divergence, while the discard and
    exhaust piles show a card just played or exhausted at cost 0 while its soul or ExhaustCardEffect runs, which the
    engine lands at once: notes/communication-mod-notes.md "Costs everywhere?")."""
    cs = ((cm.get("game_state") or {}).get("combat_state")) or {}
    p = eng.get("player") or {}
    out = []
    for pile, key in (("hand", "hand"), ("draw", "draw_pile")):
        for j, (o, c) in enumerate(zip(p.get(pile) or [], cs.get(key) or [])):
            card = eng["cards"][o]
            if c.get("uuid") in skip or (card["id"], card["times_upgraded"]) != (c["id"], c["upgrades"]):
                continue
            if card["cost_for_turn"] != c["cost"]:
                out.append(f"cost ({pile} {j}, {card['id']}+{card['times_upgraded']}): engine costForTurn "
                           f"{card['cost_for_turn']} (cost {card['cost']}) != game {c['cost']}")
    return out


def _power_id(pid: str) -> str:
    """A power's id as the contract dumps it: TheBombPower's ID is ``"TheBomb" + bombIdOffset``, a
    JVM-global counter (J:powers/TheBombPower.java:18-23), so the game reports ``TheBomb0``,
    ``TheBomb1``, ...; the engine and the oracle write ``TheBomb`` for every bomb
    (canonical_state.md, power ``id``). The only power with a per-object id."""
    return "TheBomb" if pid.startswith("TheBomb") and pid[7:].isdigit() else pid


def _powers(ps) -> list[tuple]:
    return [(_power_id(p["id"]), p["amount"]) for p in ps]


def true_victory(eng: dict) -> bool:
    """The engine is in the TrueVictoryRoom (the Heart killed; the final act)."""
    return eng["room"]["class"].rsplit(".", 1)[-1] == "TrueVictoryRoom"


def _keys(eng: dict) -> dict[str, bool]:
    """The engine's three keys as CommunicationMod's ``keys`` spells them (all false while the
    final act is off: ``run.final_act`` is absent)."""
    fa = eng["run"].get("final_act") or {}
    return {k: bool(fa.get(f"has_{k}_key", False)) for k in ("ruby", "emerald", "sapphire")}


def _expected_screens(kind: str, eng: dict) -> set[str]:
    if kind == "TERMINAL":
        # A run's VICTORY (the only TERMINAL compared as a decision): the Spire Heart's dialog in
        # Act 3's VictoryRoom, or after the Heart the TrueVictoryRoom's VictoryScreen.
        return {"GAME_OVER"} if true_victory(eng) else {"EVENT"}
    screen = eng["ui"]["screen"]
    if kind == "MAP":
        # The map screen, or a done room's Proceed (the room's own screen type in CommunicationMod).
        return {"MAP"} if screen == "MAP" else {"COMPLETE", "EVENT", "CHEST", "REST", "SHOP_ROOM", "NONE"}
    if kind == "SHOP":
        return {"SHOP_SCREEN"} if screen == "SHOP" else {"SHOP_ROOM"}
    return _SCREEN.get(kind, set())


# CommunicationMod's ``event_id`` (the event class's static ``ID``; "Neow Event" for Neow) of each
# event class the engine dumps (``room.event.class``'s last part), from the game's sources.
EVENT_ID = {
    "NeowEvent": "Neow Event", "AccursedBlacksmith": "Accursed Blacksmith", "Addict": "Addict",
    "BackToBasics": "Back to Basics", "Beggar": "Beggar", "BigFish": "Big Fish",
    "Bonfire": "Bonfire Elementals", "Cleric": "The Cleric", "Colosseum": "Colosseum",
    "CursedTome": "Cursed Tome", "DeadAdventurer": "Dead Adventurer", "Designer": "Designer",
    "DrugDealer": "Drug Dealer", "Duplicator": "Duplicator", "FaceTrader": "FaceTrader", "Falling": "Falling",
    "ForgottenAltar": "Forgotten Altar", "FountainOfCurseRemoval": "Fountain of Cleansing", "Ghosts": "Ghosts",
    "GoldenIdolEvent": "Golden Idol", "GoldenWing": "Golden Wing", "GoldShrine": "Golden Shrine",
    "GoopPuddle": "World of Goop", "GremlinMatchGame": "Match and Keep!",
    "GremlinWheelGame": "Wheel of Change", "KnowingSkull": "Knowing Skull", "Lab": "Lab",
    "LivingWall": "Living Wall", "MaskedBandits": "Masked Bandits", "MindBloom": "MindBloom",
    "MoaiHead": "The Moai Head", "Mushrooms": "Mushrooms", "MysteriousSphere": "Mysterious Sphere",
    "Nest": "Nest", "Nloth": "N'loth", "NoteForYourself": "NoteForYourself", "PurificationShrine": "Purifier",
    "ScrapOoze": "Scrap Ooze", "SecretPortal": "SecretPortal", "SensoryStone": "SensoryStone",
    "ShiningLight": "Shining Light", "SpireHeart": "Spire Heart", "Sssserpent": "Liars Game",
    "TheJoust": "The Joust", "TheLibrary": "The Library", "TheMausoleum": "The Mausoleum",
    "TombRedMask": "Tomb of Lord Red Mask", "Transmogrifier": "Transmorgrifier",
    "UpgradeShrine": "Upgrade Shrine", "Vampires": "Vampires", "WeMeetAgain": "WeMeetAgain",
    "WindingHalls": "Winding Halls", "WomanInBlue": "The Woman in Blue",
}

# Decision kinds whose ``opt`` inputs and CommunicationMod's ``choice_list`` enumerate the same
# choices (the translator's index maps rely on it): checked before every ``choose``.
_SAME_CHOICES = {"NEOW", "EVENT", "MATCH_GAME", "CAMPFIRE", "BOSS_RELIC"}


def _id(x) -> str | None:
    """A relic or potion field of the dump: an id, or an object holding one."""
    return x["id"] if isinstance(x, dict) else x


def grid_cards(eng: dict) -> list[int] | None:
    """The engine's grid's cards (ordinals): ``ui.grid.target``, a list or a pile's name."""
    target = (eng["ui"].get("grid") or {}).get("target")
    return eng["player"][target] if isinstance(target, str) else target


def compare(
    eng: dict,
    kind: str,
    outcome: str | None,
    cm: dict,
    legal: list[str] | None = None,
    seed: int | None = None,
    exhaust_any_order: bool = False,
    character: str | None = None,
) -> list[str]:
    """Differences between the engine's state ``eng`` at decision ``kind`` (``outcome`` at
    TERMINAL, ``legal`` its legal inputs) and CommunicationMod's message ``cm``; ``seed`` (the
    game's long), when given, is checked too, and so is ``character`` (the shadow's class, an env name: `PLAYER_CLASS`;
    the canonical state does not dump the class) against the game's ``class``. ``exhaust_any_order``: the exhaust
    pile, and a grid of its cards (Exhume's), are compared as multisets (`agent.EtherealOrder`, R-ETHEREAL's
    tolerance); strict order otherwise."""
    d: list[str] = []
    if "error" in cm:
        return [f"the game answered with an error: {cm['error']}"]
    gs = cm.get("game_state")
    if not cm.get("in_game") or gs is None:
        return [f"the game is not in a run (engine at {kind})"]

    def eq(what: str, ours, theirs) -> None:
        if ours != theirs:
            d.append(f"{what}: engine {ours!r} != game {theirs!r}")

    if seed is not None:
        eq("seed", seed, gs.get("seed"))
    if character is not None and "class" in gs:
        eq("class", PLAYER_CLASS.get(character, character), gs["class"])

    if kind == "TERMINAL" and outcome != "VICTORY":
        if outcome == "DEATH":
            eq("screen at DEATH", "GAME_OVER", gs.get("screen_type"))
        elif outcome == "ACT_END":
            # Proceed from the boss treasure room starts the next act, or first shows a tip
            # (`screen_name` FTUE, e.g. leaving the boss chest's rewards behind) in that room.
            at_tip = gs.get("room_type") == "TreasureRoomBoss" and gs.get("screen_name") == "FTUE"
            if not at_tip:
                eq("act after ACT_END", eng["run"]["act"] + 1, gs.get("act"))
        return d

    # The run's RNG streams, `[s0, s1, counter]` each, when the game reports them (the bridge's
    # own mod, java/bridge-mod): any difference is a hidden divergence caught where it happens.
    game_rng = gs.get("rng")
    if game_rng is not None:
        for name, ours in eng["rng"].items():
            # CommunicationMod's Gson drops null values: an absent stream is a null one.
            if name == "neowRng" and ours is None:
                # Neow's stream is made when the blessing is rolled (the game's NeowEvent.blessing, a static field):
                # before that a fresh game has none, and a game that has played a run already still holds that run's
                # (the second run of a launch that stays open, `agent.next_run`), which the blessing replaces.
                continue
            if ours != game_rng.get(name):
                d.append(f"rng {name}: engine {ours!r} != game {game_rng[name]!r}")

    # The final act (module docs): the keys always (CommunicationMod reports them); the bridge mod's
    # availability flag always, its burning nodes and the facing while the final act is on.
    if gs.get("keys") is not None:
        eq("keys", _keys(eng), {k: bool(gs["keys"].get(k)) for k in ("ruby", "emerald", "sapphire")})
    mod = gs.get("selfsts") or {}
    final = eng["run"].get("final_act")
    if "final_act" in mod:
        eq("final act available", final is not None, bool(mod["final_act"]))
    if final is not None and "emerald_nodes" in mod:
        eq("burning elite nodes", [list(n) for n in final["emerald_nodes"]], [list(n) for n in mod["emerald_nodes"]])
    if final is not None and "flip_horizontal" in mod:
        eq("facing_left (flipHorizontal)", eng["player"]["flip_horizontal"], bool(mod["flip_horizontal"]))
    d += mod_fields(eng, mod)  # (version 18: the stance and the other characters' counters)

    want = _expected_screens(kind, eng)
    if gs.get("screen_type") not in want:
        d.append(f"screen: engine {kind} (expects {sorted(want)}) != game {gs.get('screen_type')}")
    p = eng["player"]
    run = eng["run"]
    cards = eng["cards"]
    eq("hp", p["hp"], gs["current_hp"])
    eq("max_hp", p["max_hp"], gs["max_hp"])
    eq("gold", p["gold"], gs["gold"])
    eq("floor", run["floor"], gs["floor"])
    eq("act", run["act"], gs["act"])
    eq("ascension", run["ascension"], gs["ascension_level"])
    eq("boss", run["boss_key"], gs["act_boss"])
    eq("room", eng["room"]["class"].rsplit(".", 1)[-1], gs.get("room_type"))
    eq("deck", _card_keys(cards, p["master_deck"]), _cm_card_keys(gs["deck"]))
    d += card_misc("deck", cards, p["master_deck"], gs["deck"])
    eq("relics", [(r["id"], r["counter"]) for r in p["relics"]], [(r["id"], r["counter"]) for r in gs["relics"]])
    eq(
        "potions",
        [q["id"] if q else "Potion Slot" for q in p["potions"]],
        [q["id"] for q in gs["potions"]],
    )

    cs = gs.get("combat_state")
    in_combat = eng["room"]["phase"] == "COMBAT"
    if in_combat != (cs is not None):
        d.append(f"combat: engine room phase {eng['room']['phase']} but the game's combat_state is "
                 f"{'present' if cs is not None else 'absent'}")
    elif cs is not None:
        cp = cs["player"]
        eq("block", p["block"], cp["block"])
        eq("energy", p["energy"], cp["energy"])
        eq("player powers", _powers(p["powers"]), _powers(cp["powers"]))
        if "orbs" in cp:  # one entry per slot, the empty ones included (module docs)
            eq("orbs", _orbs(p.get("orbs")), _cm_orbs(cp["orbs"]))
        eq("hand", _card_keys(cards, p["hand"]), _cm_card_keys(cs["hand"]))
        eq("draw pile", _card_keys(cards, p["draw"]), _cm_card_keys(cs["draw_pile"]))
        eq("discard pile", _card_keys(cards, p["discard"]), _cm_card_keys(cs["discard_pile"]))
        if exhaust_any_order:
            eq("exhaust pile (any order)", sorted(_card_keys(cards, p["exhaust"])), sorted(_cm_card_keys(cs["exhaust_pile"])))
        else:
            eq("exhaust pile", _card_keys(cards, p["exhaust"]), _cm_card_keys(cs["exhaust_pile"]))
        for what, pile, key in (("hand", "hand", "hand"), ("draw pile", "draw", "draw_pile"),
                                ("discard pile", "discard", "discard_pile"), ("exhaust pile", "exhaust", "exhaust_pile")):
            d += card_misc(what, cards, p[pile], cs[key], any_order=exhaust_any_order and pile == "exhaust")
        eq("monster count", len(eng["monsters"]), len(cs["monsters"]))
        for k, (m, cm_m) in enumerate(zip(eng["monsters"], cs["monsters"])):
            # CommunicationMod's `is_gone` is `isDeadOrEscaped()`: isDying || halfDead || isEscaping.
            gone = m["is_dying"] or m["half_dead"] or m["is_escaping"]
            eq(f"monster {k} id", m["id"], cm_m["id"])
            eq(f"monster {k} gone", gone, cm_m["is_gone"])
            if gone:
                continue
            eq(f"monster {k} hp", (m["hp"], m["max_hp"]), (cm_m["current_hp"], cm_m["max_hp"]))
            eq(f"monster {k} block", m["block"], cm_m["block"])
            eq(f"monster {k} powers", _powers(m["powers"]), _powers(cm_m["powers"]))
            if any(r["id"] == "Runic Dome" for r in p["relics"]):
                continue  # CommunicationMod reports every intent as NONE
            mv = m["move"]
            hits = mv["multiplier"] if mv["is_multi_damage"] else 1
            # CommunicationMod's `move_adjusted_damage` is `intentDmg` for an attack (base damage
            # above 0), else the move's base damage (GameStateConverter.convertMonsterToJson).
            adjusted = m["intent_dmg"] if mv["base_damage"] > 0 else mv["base_damage"]
            eq(
                f"monster {k} move",
                (m["intent"], mv["next_move"], mv["base_damage"], adjusted, hits),
                (cm_m["intent"], cm_m["move_id"], cm_m["move_base_damage"], cm_m["move_adjusted_damage"], cm_m["move_hits"]),
            )

    ss = gs.get("screen_state") or {}
    ui = eng["ui"]
    st = gs.get("screen_type")
    opts = [x for x in legal or [] if x.startswith("opt ")]
    if legal is not None and (kind in _SAME_CHOICES or (kind == "MAP" and ui["screen"] == "MAP")):
        eq("choice count", len(opts), len(gs.get("choice_list") or []))
    if st == "CARD_REWARD" and "card_reward" in ui:
        eq("card reward", _card_keys(cards, ui["card_reward"]["reward_group"]), _cm_card_keys(ss["cards"]))
        d += card_misc("card reward", cards, ui["card_reward"]["reward_group"], ss["cards"])
    elif st == "COMBAT_REWARD" and "combat_reward" in ui:
        rewards = ui["combat_reward"]["rewards"]
        ours = []
        for r in rewards:
            item = (r["type"],)
            if r["type"] in ("GOLD", "STOLEN_GOLD"):
                item += (r["gold"] + r["bonus_gold"],)
            elif r["type"] == "RELIC":
                item += (_id(r["relic"]),)
            elif r["type"] == "POTION":
                item += (_id(r["potion"]),)
            elif r["type"] == "SAPPHIRE_KEY":
                # The chest's key and its relic (`relicLink`): the partner's index in the same list.
                link = r.get("relic_link")
                item += (_id(rewards[link]["relic"]) if link is not None else None,)
            ours.append(item)
        theirs = []
        for r, o in zip(ss["rewards"], ours + [None] * len(ss["rewards"])):
            item = (r["reward_type"],)
            if r["reward_type"] in ("GOLD", "STOLEN_GOLD"):
                item += (r["gold"],)
            elif r["reward_type"] == "RELIC":
                item += (r["relic"]["id"],)
            elif r["reward_type"] == "POTION":
                item += (r["potion"]["id"],)
            elif r["reward_type"] == "SAPPHIRE_KEY":
                # The game's `relicLink` outlives its item on the screen; the engine's link does not.
                link = (r.get("link") or {}).get("id")
                item += (None if o is not None and o[:1] == ("SAPPHIRE_KEY",) and o[1] is None else link,)
            theirs.append(item)
        eq("combat rewards", ours, theirs)
    elif st == "SHOP_SCREEN" and "shop" in ui:
        sh = ui["shop"]
        ours_cards = list(zip(_card_keys(cards, sh["colored_cards"]), sh["prices"]["colored"])) + list(
            zip(_card_keys(cards, sh["colorless_cards"]), sh["prices"]["colorless"])
        )
        eq("shop cards", ours_cards, [((c["id"], c["upgrades"]), c["price"]) for c in ss["cards"]])
        d += card_misc("shop cards", cards, list(sh["colored_cards"]) + list(sh["colorless_cards"]), ss["cards"])
        eq("shop relics", [(r["id"], r["price"]) for r in sh["relics"]], [(r["id"], r["price"]) for r in ss["relics"]])
        eq("shop potions", [(q["id"], q["price"]) for q in sh["potions"]], [(q["id"], q["price"]) for q in ss["potions"]])
        eq("purge", (sh["purge_available"], sh["actual_purge_cost"]), (ss["purge_available"], ss["purge_cost"]))
    elif st == "GRID" and "grid" in ui:
        # The grid shows one of the player's piles (canonical_state.md §6 `ui.grid.target`) or a list.
        target = grid_cards(eng) or []
        if exhaust_any_order and target and set(target) <= set(p["exhaust"]):
            # Exhume's grid: the exhaust pile, in the game's order (`agent.EtherealOrder.grid_pick`).
            eq("grid (any order)", sorted(_card_keys(cards, target)), sorted(_cm_card_keys(ss["cards"])))
            eq("grid selected (any order)", sorted(_card_keys(cards, ui["grid"]["selected"])),
               sorted(_cm_card_keys(ss["selected_cards"])))
            d += card_misc("grid", cards, target, ss["cards"], any_order=True)
        else:
            eq("grid", _card_keys(cards, target), _cm_card_keys(ss["cards"]))
            eq("grid selected", _card_keys(cards, ui["grid"]["selected"]), _cm_card_keys(ss["selected_cards"]))
            d += card_misc("grid", cards, target, ss["cards"])
            d += card_misc("grid selected", cards, ui["grid"]["selected"], ss["selected_cards"])
    elif st == "HAND_SELECT" and "hand_select" in ui:
        eq("hand select count", ui["hand_select"]["num_cards_to_select"], ss["max_cards"])
        eq("hand select selected", _card_keys(cards, ui["hand_select"]["selected"]), _cm_card_keys(ss["selected"]))
        d += card_misc("hand select selected", cards, ui["hand_select"]["selected"], ss["selected"])
    elif st == "EVENT" and (kind == "TERMINAL" or eng["room"]["class"].rsplit(".", 1)[-1] == "VictoryRoom"):
        # A run's VICTORY, or with the three keys SpireHeart's pages (one button each): the
        # VictoryRoom's event, which the canonical dump does not write (`room.event` is an
        # EventRoom's or NeowRoom's).
        eq("event", "Spire Heart", ss.get("event_id"))
    elif st == "GAME_OVER" and kind == "TERMINAL" and true_victory(eng):
        eq("victory screen", True, ss.get("victory"))  # the Heart's death: the VictoryScreen
    elif st == "EVENT" and eng["room"].get("event"):
        ev = eng["room"]["event"]
        # The event itself (a roll the engine and the game made apart, e.g. Secret Portal's gate,
        # would otherwise show only once its buttons are pressed).
        cls = ev["class"].rsplit(".", 1)[-1]
        if cls in EVENT_ID and "event_id" in ss:
            eq("event", EVENT_ID[cls], ss["event_id"])
        # With a dialog shown both list its buttons; without one (the Wheel of Change's spin,
        # Match and Keep's board) CommunicationMod lists stand-ins, compared by count above.
        if ev.get("dialog_options") and kind in ("NEOW", "EVENT"):
            eq("event options disabled", list(ev["dialog_options"]), [o["disabled"] for o in ss.get("options") or []])
    elif st == "BOSS_REWARD" and "boss_relic" in ui:
        eq("boss relics", list(ui["boss_relic"]["relics"]), [r["id"] for r in ss.get("relics") or []])
    elif st == "REST" and "campfire" in eng["room"]:
        # CommunicationMod lists the usable buttons until the room is COMPLETE, then none.
        ours = [
            b["class"].rsplit(".", 1)[-1].removesuffix("Option").lower()
            for b in eng["room"]["campfire"]["buttons"]
            if b["usable"]
        ] if eng["room"]["phase"] != "COMPLETE" else []
        eq("campfire options", ours, ss.get("rest_options"))
    elif st == "MAP":
        node = run["curr_map_node"]
        cur = ss.get("current_node")
        if cur is not None and node is not None:
            eq("map node", list(node), [cur["x"], cur["y"]])
    return d
