package selfsts.bridge;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.megacrit.cardcrawl.actions.GameActionManager;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.neow.NeowEvent;
import com.megacrit.cardcrawl.orbs.AbstractOrb;
import com.megacrit.cardcrawl.random.Random;
import com.megacrit.cardcrawl.rewards.RewardItem;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;

/**
 * Adds the run's RNG streams to CommunicationMod's state message (its {@code game_state} object,
 * key {@code rng}), as the canonical state spells them (docs/contracts/canonical_state.md §7): each
 * of the 13 {@code AbstractDungeon} streams and {@code NeowEvent.rng} is {@code [s0, s1, counter]}
 * ({@code random.getState(0)}, {@code random.getState(1)}, {@code counter}); a null stream is left out (CommunicationMod's Gson
 * drops null values).
 *
 * <p>Observation only: reading a generator's state draws nothing. The golden test's bridge
 * (python/sts_bridge) compares the streams at every decision and resynchronises the engine's after
 * a frame-time hazard (Discovery's per-frame regenerations, a curse's transform preview).
 *
 * <p>Also {@code playtime}, {@code CardCrawlGame.playtime} (seconds of frame time since the run
 * began): Secret Portal's gate in TheBeyond's shrine roll reads it (J:dungeons/AbstractDungeon.java:
 * 2062-2064), which the engine takes as passed, so a full run's bridge waits on the map until it is;
 * and {@code selfsts}, this mod's {@code version}, so the bridge can tell an older build.
 *
 * <p>Version 4 (the final act) adds to {@code selfsts}: {@code final_act} ({@code
 * Settings.isFinalActAvailable}: whether the profile's three {@code _WIN} prefs turned it on at
 * {@code start}), {@code emerald_nodes} (the current map's nodes with {@code hasEmeraldKey}, the
 * burning elite, as {@code [x, y]} in row then column order: CommunicationMod's map has no such
 * field), {@code flip_horizontal} (the player's {@code flipHorizontal}: the Surrounded facing),
 * and {@code communication_mod} (CommunicationMod's version, which {@link SurroundedFacingPatch} is
 * pinned to: the game does not start with another). Version 11 adds {@code souls} ({@link SoulsReport}). Version 18
 * adds the other characters' state CommunicationMod leaves out ({@link #characterState}: the stance and four counters).
 */
@SpirePatch(cls = "communicationmod.GameStateConverter", method = "getGameState")
public class RngStatePatch {
  /**
   * This mod's state additions: 1 the streams; 2 playtime and this marker (with the O6 patch's flag,
   * {@code o6}); 3 the O6 patch gone (2026-10-07: R-SHARD keeps Prismatic Shard in the pools on every
   * side, docs/DEVIATIONS.md §8), so the mod is observation-only again; 4 the final act's fields and
   * the Surrounded facing patch ({@link SurroundedFacingPatch}: CommunicationMod's targeted {@code
   * play} and {@code potion use} turn the player as the game's own clicks do); 5 the HUD's overlay
   * ({@link HudOverlay}: render-only, on only under {@code -Dselfsts.hud.port}); 6 the HUD's text
   * 20% larger and its box's width steadier (the agent's side unchanged: version 5's HUD still works);
   * 7 the HUD's own fonts, rasterized at that size (the tips' fonts scaled up drew jagged); 8 Secret
   * Portal's playtime gate open under {@code -Dselfsts.portal=open} ({@link PortalGatePatch}), and
   * {@code portal_open} in {@code selfsts}; 10 the win-probability panel ({@link WPanel}: the overlay keeps the
   * latest {@code w} payload beside the latest {@code lines}; render-only, on only under {@code -Dselfsts.hud.port}).
   * (9 was skipped: a shelved cap on Discovery's regenerations, a build that changed a game rule and never landed;
   * never to be reused.) 11 {@code souls} in {@code selfsts} ({@link SoulsReport}: the combat cards whose soul has not
   * landed; the agent waits on it before Liquid Memories, 2026-11-18); 12 the {@code ExhaustCardEffect}s' cards in it too
   * (the agent waits on them before Exhume under Corruption, 2026-11-18); 13 the advisor ({@link Advisor}: {@code
   * autoplay} in {@code selfsts}, the hotkey that flips it, the network's recommendation drawn on the game's UI,
   * {@link CardGlowPatch}'s render-only prefix; {@code idle}, whether the game stood still at the message, {@code
   * node}, the current map node as {@code [x, y]}, at a card grid's confirm step {@code grid_pick}, the grid
   * index of the card picked, and {@code played}, the count of cards used so far with the last few uuids: what the
   * agent needs to follow a human's clicks); 14 the log panel ({@link LogPanel}: the run's last rooms from the advisor's
   * payload, drawn at the top left; a key hides it; render and one key only), and {@code reward_cards} in {@code
   * selfsts} ({@link #rewardCards}: at a reward screen, each card reward's cards, which CommunicationMod names only
   * once the reward is opened); 15 the deck panel ({@link DeckPanel}: the player's cards by name in columns, the piles
   * read at render time; a key hides it; render and one key only), {@code deck=N}, its cells drawn, in {@code marks},
   * and the win-probability panel and the advisor's on the left, under the log panel; 16 the log panel drawn in
   * every fight (it was left out where it would cover a monster or its intent: the Spire Shield's; its key hides it);
   * 17 the log panel's win column (the payload's {@code w} on a row: the win probability at the floor's end and its
   * change; an older jar ignores it) and its width 600; 18 the other characters' state CommunicationMod leaves out
   * ({@link #characterState}: {@code stance}, {@code max_orbs}, {@code mantra_gained}, {@code channeled}, {@code
   * last_card_type} in {@code selfsts}; observation only; the multi-character port's bridge, 2026-11-24); 19 the win
   * rate if an option is taken ({@link Advisor}: a mark's {@code win}, drawn as a second label above the
   * probability's, and the colour {@code win}, blue by default; drawing only; 2026-12-04); 20 a card put back at a
   * hand selection returns to its place in the hand ({@link HandOrderPatch}: the one part that changes the game;
   * {@code hand_order} in {@code selfsts} says it is on, and the agent then follows a changed pick; a local
   * addition, 2026-12-05); 21 the list of keys ({@link Advisor#keys}: K or F1 shows it; the panels' titles name no
   * key any more; the autoplay key says what it did in a notice that fades), and {@code
   * hints} and {@code keys} in {@code selfsts} (whether the suggestions are shown, the list's rows as last drawn: a
   * run's log then tells hints hidden by their key from hints the agent had none of; a local addition, 2026-12-05);
   * 22 {@code played} keeps the last forty cards used, with {@code turns}, the turn each was used in, and {@code
   * targets}, the monster each was aimed at ({@link UsedTargetPatch}; cards clicked faster than the game resolves
   * them, END TURN among them: the agent follows them from this list), and {@code
   * frames} in {@code selfsts} ({@link Advisor#frames}: the frames drawn, how many were late, and how long
   * CommunicationMod took to build a message, {@link DumpTimePatch}; a local addition, 2026-12-05); and a card marked
   * at several targets is labelled with each target's own probability, not their sum ({@link Advisor});
   * 23 {@code search} in {@code selfsts} (whether the search-backed suggestions are asked for: the advisor's key
   * {@code T}), the payload's {@code search} and a mark's {@code note} ({@link Advisor}; a local addition,
   * 2026-12-05); 24 the advised run as a panel of the main menu's Play screen while the agent waits there, its
   * clicks counted in {@code selfsts_menu} of the main menu's message ({@link AdvisedRun}); the hints' key says
   * nothing any more, and a payload that came while the hints were hidden is shown when they are shown again
   * ({@link Advisor}; local additions, 2026-12-05); 25 CommunicationMod's cancel command on a reward screen that
   * shows the game's cancel button (Orrery's, Cauldron's, Tiny House's: {@link RewardCancel}; a local addition,
   * 2026-12-05); 26 a mark's {@code pip} in place of its {@code note}: what the search has to do with the move, as a
   * diamond inside the mark's own label ({@link Advisor}; a local addition, 2026-12-06); 27 the overlay's panels are
   * their run's: the last run's win-probability panel is not drawn over the next run ({@link HudOverlay}; a local
   * addition, 2026-12-06).
   */
  public static final int VERSION = 27;

  public static java.util.HashMap<String, Object> Postfix(java.util.HashMap<String, Object> __result) {
    LinkedHashMap<String, Object> rng = new LinkedHashMap<>();
    put(rng, "monsterRng", AbstractDungeon.monsterRng);
    put(rng, "mapRng", AbstractDungeon.mapRng);
    put(rng, "eventRng", AbstractDungeon.eventRng);
    put(rng, "merchantRng", AbstractDungeon.merchantRng);
    put(rng, "cardRng", AbstractDungeon.cardRng);
    put(rng, "treasureRng", AbstractDungeon.treasureRng);
    put(rng, "relicRng", AbstractDungeon.relicRng);
    put(rng, "potionRng", AbstractDungeon.potionRng);
    put(rng, "monsterHpRng", AbstractDungeon.monsterHpRng);
    put(rng, "aiRng", AbstractDungeon.aiRng);
    put(rng, "shuffleRng", AbstractDungeon.shuffleRng);
    put(rng, "cardRandomRng", AbstractDungeon.cardRandomRng);
    put(rng, "miscRng", AbstractDungeon.miscRng);
    put(rng, "neowRng", NeowEvent.rng);
    __result.put("rng", rng);
    __result.put("playtime", CardCrawlGame.playtime);
    LinkedHashMap<String, Object> mod = new LinkedHashMap<>();
    mod.put("version", VERSION);
    mod.put("portal_open", PortalGatePatch.OPEN);
    mod.put("hand_order", HandOrderPatch.on());
    mod.put("communication_mod", SurroundedFacingPatch.communicationModVersion());
    mod.put("final_act", Settings.isFinalActAvailable);
    ArrayList<Object> burning = new ArrayList<>();
    if (AbstractDungeon.map != null) {
      for (ArrayList<MapRoomNode> row : AbstractDungeon.map) {
        for (MapRoomNode n : row) {
          if (n.hasEmeraldKey) {
            burning.add(Arrays.asList(n.x, n.y));
          }
        }
      }
    }
    mod.put("emerald_nodes", burning);
    if (AbstractDungeon.player != null) {
      mod.put("flip_horizontal", AbstractDungeon.player.flipHorizontal);
    }
    ArrayList<Object> offered = rewardCards();
    if (offered != null) {
      mod.put("reward_cards", offered);
    }
    mod.put("souls", SoulsReport.pending());
    mod.put("autoplay", Advisor.autoplay);
    mod.put("hints", Advisor.hintsShown);  // (version 21: whether a run's log shows hints hidden by their key)
    mod.put("search", Advisor.searchOn);  // (version 23: the search-backed suggestions are asked for)
    mod.put("keys", HudOverlay.keysDrawn);  // (version 21: the rows of the list of keys as last drawn, 0 when not shown)
    mod.put("idle", Advisor.idle());
    mod.put("played", Advisor.played());
    mod.put("frames", Advisor.frames());
    String shown = Advisor.shown();
    if (shown != null) {
      mod.put("marks", shown);
    }
    Integer pick = Advisor.gridPick();
    if (pick != null) {
      mod.put("grid_pick", pick);
    }
    MapRoomNode at = AbstractDungeon.currMapNode;
    if (at != null) {
      mod.put("node", Arrays.asList(at.x, at.y));
    }
    characterState(mod);
    __result.put("selfsts", mod);
    return __result;
  }

  /**
   * The other characters' state CommunicationMod's message leaves out (version 18), each read on its own: a read that
   * fails leaves its key out (the bridge then does not compare it) and never stops the game. Observation only: public
   * fields, nothing written. The bridge compares each with the engine's (python/sts_bridge/compare.py {@code
   * mod_fields}):
   *
   * <ul>
   *   <li>{@code stance}: the player's {@code stance.ID} ({@code "Neutral"}, {@code "Calm"}, {@code "Wrath"}, {@code
   *       "Divinity"}; J:characters/AbstractPlayer.java:135, J:stances/AbstractStance.java:19): CommunicationMod's
   *       player has no stance, and Calm against Neutral shows nowhere else until Calm's exit;
   *   <li>{@code max_orbs}: the player's {@code maxOrbs} (J:characters/AbstractPlayer.java:134), the orb slots (in a
   *       fight the length of CommunicationMod's {@code orbs} too);
   *   <li>{@code mantra_gained}: {@code actionManager.mantraGained} (J:actions/GameActionManager.java:51);
   *   <li>{@code channeled}: {@code actionManager.orbsChanneledThisCombat} (:48) counted by each orb's {@code ID}, as
   *       the canonical state dumps it ({@code {"Frost": 2, "Lightning": 1}}; an orb with a null {@code ID} counts as
   *       {@code "Empty"});
   *   <li>{@code last_card_type}: the {@code type} name of the last card of {@code
   *       actionManager.cardsPlayedThisCombat} (:46), {@code ""} when none was played this combat.
   * </ul>
   */
  private static void characterState(LinkedHashMap<String, Object> mod) {
    AbstractPlayer p = AbstractDungeon.player;
    GameActionManager am = AbstractDungeon.actionManager;
    try {
      if (p != null && p.stance != null) {
        mod.put("stance", p.stance.ID);
      }
    } catch (Throwable e) {
      mod.remove("stance");
    }
    try {
      if (p != null) {
        mod.put("max_orbs", p.maxOrbs);
      }
    } catch (Throwable e) {
      mod.remove("max_orbs");
    }
    if (p == null || am == null) {
      return;
    }
    try {
      mod.put("mantra_gained", am.mantraGained);
    } catch (Throwable e) {
      mod.remove("mantra_gained");
    }
    try {
      LinkedHashMap<String, Integer> counts = new LinkedHashMap<>();
      for (AbstractOrb o : am.orbsChanneledThisCombat) {
        String id = o == null || o.ID == null ? "Empty" : o.ID;
        Integer n = counts.get(id);
        counts.put(id, n == null ? 1 : n + 1);
      }
      mod.put("channeled", counts);
    } catch (Throwable e) {
      mod.remove("channeled");
    }
    try {
      ArrayList<AbstractCard> played = am.cardsPlayedThisCombat;
      AbstractCard last = played.isEmpty() ? null : played.get(played.size() - 1);
      mod.put("last_card_type", last == null || last.type == null ? "" : last.type.name());
    } catch (Throwable e) {
      mod.remove("last_card_type");
    }
  }

  /**
   * At a reward screen, what each reward's card offer holds ({@code selfsts.reward_cards}, version 14): one entry a
   * reward in the screen's order (CommunicationMod's {@code screen_state.rewards}), a card reward's cards as {@code
   * {name, id, upgrades, uuid}}, null for another reward. CommunicationMod names a reward's cards only once its screen
   * is open, and an agent that reads them from its own observation may proceed without opening it: the run's summary
   * then had nothing to say of the offer. Null (the key left out) off that screen or on any failure.
   */
  private static ArrayList<Object> rewardCards() {
    try {
      if (!AbstractDungeon.isScreenUp || AbstractDungeon.screen != AbstractDungeon.CurrentScreen.COMBAT_REWARD) {
        return null;
      }
      ArrayList<Object> out = new ArrayList<>();
      for (RewardItem r : AbstractDungeon.combatRewardScreen.rewards) {
        if (r.type != RewardItem.RewardType.CARD || r.cards == null) {
          out.add(null);
          continue;
        }
        ArrayList<Object> cards = new ArrayList<>();
        for (AbstractCard c : r.cards) {
          LinkedHashMap<String, Object> card = new LinkedHashMap<>();
          card.put("name", c.name);
          card.put("id", c.cardID);
          card.put("upgrades", c.timesUpgraded);
          card.put("uuid", c.uuid.toString());
          cards.add(card);
        }
        out.add(cards);
      }
      return out;
    } catch (Throwable e) {
      return null;
    }
  }

  private static void put(LinkedHashMap<String, Object> m, String name, Random r) {
    if (r == null) {
      m.put(name, null);
      return;
    }
    ArrayList<Long> v = new ArrayList<>();
    v.add(r.random.getState(0));
    v.add(r.random.getState(1));
    v.add((long) r.counter);
    m.put(name, v);
  }
}
