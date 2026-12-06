package selfsts.bridge;

import basemod.ReflectionHacks;
import basemod.interfaces.OnCardUseSubscriber;
import basemod.interfaces.PostUpdateSubscriber;
import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.Input;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.Texture;
import com.badlogic.gdx.graphics.g2d.BitmapFont;
import com.badlogic.gdx.graphics.g2d.SpriteBatch;
import com.badlogic.gdx.graphics.g2d.TextureAtlas;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.megacrit.cardcrawl.actions.GameActionManager;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.GameCursor;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.helpers.FontHelper;
import com.megacrit.cardcrawl.helpers.Hitbox;
import com.megacrit.cardcrawl.helpers.ImageMaster;
import com.megacrit.cardcrawl.helpers.controller.CInputHelper;
import com.megacrit.cardcrawl.helpers.input.InputHelper;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.rewards.chests.AbstractChest;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.rooms.CampfireUI;
import com.megacrit.cardcrawl.rooms.RestRoom;
import com.megacrit.cardcrawl.rooms.ShopRoom;
import com.megacrit.cardcrawl.rooms.TreasureRoom;
import com.megacrit.cardcrawl.rooms.TreasureRoomBoss;
import com.megacrit.cardcrawl.screens.CardRewardScreen;
import com.megacrit.cardcrawl.screens.select.BossRelicSelectScreen;
import com.megacrit.cardcrawl.screens.select.GridCardSelectScreen;
import com.megacrit.cardcrawl.screens.mainMenu.MenuCancelButton;
import com.megacrit.cardcrawl.shop.ShopScreen;
import com.megacrit.cardcrawl.shop.StorePotion;
import com.megacrit.cardcrawl.shop.StoreRelic;
import com.megacrit.cardcrawl.ui.buttons.EndTurnButton;
import com.megacrit.cardcrawl.ui.buttons.LargeDialogOptionButton;
import com.megacrit.cardcrawl.ui.buttons.ProceedButton;
import com.megacrit.cardcrawl.ui.buttons.SingingBowlButton;
import com.megacrit.cardcrawl.ui.buttons.SkipCardButton;
import com.megacrit.cardcrawl.ui.campfire.AbstractCampfireOption;
import com.megacrit.cardcrawl.ui.panels.EnergyPanel;
import com.megacrit.cardcrawl.ui.panels.PotionPopUp;
import communicationmod.ChoiceScreenUtils;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;

/**
 * The advisor (version 13; the agent's side is python/sts_bridge/advisor.py): a hotkey that hands the run from the
 * network to the human and back, and the network's recommendation drawn on the game's own UI while the human plays.
 *
 * <p><b>The toggle.</b> {@link #autoplay} says who plays; the hotkey ({@code -Dselfsts.advisor.key}, a libGDX key name,
 * default {@code P}) flips it, {@code -Dselfsts.autoplay=off} starts a run with the human playing, and {@link
 * RngStatePatch} reports it as {@code selfsts.autoplay} on every message. The mod only says so: the agent stops sending
 * commands when it reads false, and follows the human's clicks from the states CommunicationMod reports. The key is
 * read only in a run and only once the agent has sent an advisor payload (an agent that knows nothing of the advisor
 * never sees the flag move).
 *
 * <p><b>The recommendation.</b> The agent sends, on the overlay's port ({@link HudOverlay}), {@code {"adv": {"seq",
 * "auto", "lost", "screen", "floor", "hand", "marks": [{"cmd", "p", "uuid", "win"}], "lines", "style"}}}: each mark is the
 * CommunicationMod command autoplay would send for an action ({@code play 3 1}, {@code end}, {@code choose 2}, {@code
 * proceed}, {@code return}, {@code potion use 0 1}) with the policy's probability {@code p}; the first is the
 * network's choice. The mod resolves each command to the thing a click would hit, as CommunicationMod's {@code
 * ChoiceScreenUtils} does to execute it (a hand card, a monster, the end-turn button, a map node, a reward, an event
 * button, a shop item, ...), and draws: a soft glow behind a card (the game's own glow shape, in the advisor's
 * colour: {@link CardGlowPatch}), a reticle around anything else and around a targeted monster, and the probability
 * as a small label. Alternatives are drawn fainter.
 *
 * <p><b>Never a stale mark.</b> Marks are drawn only while the game stands where the payload was computed: the screen
 * type and floor are the payload's, the hand's cards are the payload's (by uuid, in order), a fight is idle (waiting
 * on the user, nothing queued), and a fingerprint of the visible state equals the one taken when the payload arrived.
 * A click moves one of them, and the marks are gone until the agent's next payload.
 *
 * <p><b>The log panel</b> (version 14; {@link LogPanel}): the payload's {@code log}, the run's last rooms, drawn at
 * the top left by {@link HudOverlay}; a second key ({@code -Dselfsts.log.key}, default {@code L}) hides and shows it.
 *
 * <p><b>The deck panel</b> (version 15; {@link DeckPanel}): the payload's {@code deck} says how to draw the player's
 * cards by name, which {@link HudOverlay} reads from the game's piles; a third key ({@code -Dselfsts.deck.key},
 * default {@code C}) hides and shows it.
 *
 * <p><b>The win rate if an option is taken</b> (version 19; the agent's side is python/sts_bridge/winif.py): a mark's
 * {@code win}, a short text ({@code 91.3%}) the agent adds to the payload a moment after the mark itself (the same
 * {@code seq}: nothing fades in again), drawn as a second label above the probability's, in the style's {@code win}
 * colour (blue by default); the panel's segments of colour {@code win} are drawn in it too ({@link #winColor}).
 *
 * <p><b>Render- and input-only.</b> Nothing of the game's is written: the hotkey flips this class's flag, the
 * drawing reads hitboxes and card positions. A failure turns the advisor's drawing off for the run. (One exception:
 * under a mark on the Proceed button, the button is shown and put in place at once: {@link ProceedNow}.)
 */
public final class Advisor implements PostUpdateSubscriber, OnCardUseSubscriber {
  public static final String AUTOPLAY_PROPERTY = "selfsts.autoplay";
  public static final String KEY_PROPERTY = "selfsts.advisor.key";
  static final long STALE_NANOS = 4_000_000_000L;
  static final int MAX_MARKS = 8;
  static final float FADE_SECONDS = 0.22F;

  /** Who plays: the agent (true) or the human (false). Written by the hotkey alone, on the game's thread. */
  public static volatile boolean autoplay = !"off".equalsIgnoreCase(System.getProperty(AUTOPLAY_PROPERTY, "on"));
  private static int key = Input.Keys.P;
  static String keyName = "P";
  /** The log panel's key ({@link LogPanel}; {@code -Dselfsts.log.key}, default {@code L}) and whether it is shown. */
  public static final String LOG_KEY_PROPERTY = "selfsts.log.key";
  private static int logKey = Input.Keys.L;
  static String logKeyName = "L";
  static volatile boolean logShown = !"off".equalsIgnoreCase(System.getProperty("selfsts.log", "on"));
  /** The deck panel's key ({@link DeckPanel}; {@code -Dselfsts.deck.key}, default {@code C}) and whether it is shown. */
  public static final String DECK_KEY_PROPERTY = "selfsts.deck.key";
  private static int deckKey = Input.Keys.C;
  static String deckKeyName = "C";
  static volatile boolean deckShown = !"off".equalsIgnoreCase(System.getProperty("selfsts.deck", "on"));
  /**
   * The advisor's own panel ("You play" and the options' list): its key ({@code -Dselfsts.panel.key}, default {@code
   * O}) and whether it is shown. {@code -Dselfsts.panel=off} starts with it hidden, as {@code -Dselfsts.deck=off} and
   * {@code -Dselfsts.log=off} do for the deck's and the log's panels; each one's key shows it. Hidden, the marks on the
   * game's UI stay, and so does the notice that the agent lost track of the game. (A local addition to the released
   * mod.)
   */
  public static final String PANEL_KEY_PROPERTY = "selfsts.panel.key";
  public static final String PANEL_PROPERTY = "selfsts.panel";
  private static int panelKey = Input.Keys.O;
  static String panelKeyName = "O";
  static volatile boolean panelShown = !"off".equalsIgnoreCase(System.getProperty(PANEL_PROPERTY, "on"));
  /**
   * The suggestions' key ({@code -Dselfsts.hints.key}, default {@code H}) and whether they are shown ({@code
   * -Dselfsts.hints=off} starts with them hidden): the marks on the game's UI and the panel's lines naming the
   * network's choice while the human plays. Hidden, the agent still follows the game; the key shows them again at once.
   * (A local addition to the released mod.)
   */
  public static final String HINTS_KEY_PROPERTY = "selfsts.hints.key";
  public static final String HINTS_PROPERTY = "selfsts.hints";
  private static int hintsKey = Input.Keys.H;
  static String hintsKeyName = "H";
  static volatile boolean hintsShown = !"off".equalsIgnoreCase(System.getProperty(HINTS_PROPERTY, "on"));
  /**
   * The search-backed suggestions' key ({@code -Dselfsts.search.key}, default {@code T}) and whether they are asked
   * for ({@code -Dselfsts.search=on} starts with them on; version 23): the mod only says so ({@code selfsts.search} on
   * every message), the agent then asks its search for the move at each decision the human has and marks that one
   * once it is there (python/sts_bridge/searchhint.py). The payload's {@code search} says what the agent has: absent,
   * no search is set up and the key only says so; {@code off}, {@code loading}, {@code ready}, {@code failed}. A mark's
   * {@code pip} (version 26) says what the search has to do with it, as a small diamond inside the mark's own label,
   * left of its number: {@code wait}, the search is still running (hollow, breathing with the mark); {@code done}, the
   * search has answered and the move is its own too (full); {@code moved}, the move is the search's and not the
   * network's (full, the label in the search's colour, the style's {@code search}). Versions 23 to 25 drew a text above
   * the label instead ({@code note}: a row of its own, taller than the mark needs and over whatever stands above it).
   * (A local addition to the released mod.)
   */
  public static final String SEARCH_KEY_PROPERTY = "selfsts.search.key";
  public static final String SEARCH_PROPERTY = "selfsts.search";
  private static int searchKey = Input.Keys.T;
  static String searchKeyName = "T";
  static volatile boolean searchOn = "on".equalsIgnoreCase(System.getProperty(SEARCH_PROPERTY, "off"));
  /**
   * The key that lists this overlay's keys ({@code -Dselfsts.keys.key}, default {@code K}; F1 does the same) and
   * whether the list is shown ({@link #keys}). The panels name no key of their own since version 21 (the user,
   * 2026-12-05: the advisor's title line with its three key hints ran past its box; "we can remove button hints in
   * general and just have one button the user can hit to check all keyboard shortcuts"). (A local addition to the
   * released mod.)
   */
  public static final String KEYS_KEY_PROPERTY = "selfsts.keys.key";
  private static int keysKey = Input.Keys.K;
  static String keysKeyName = "K";
  static volatile boolean keysShown;
  /**
   * What the suggestions' key or the autoplay key just did, shown for {@link #NOTICE_NANOS} in the middle of the
   * window ({@link HudOverlay}; version 21): with the panels hidden and nothing marked at the moment, neither key
   * changes anything else on the screen (the user, 2026-12-05: "hitting H doesnt work", at a screen the agent had no
   * hint for).
   */
  private static volatile String notice;
  private static volatile long noticeAt;
  static final long NOTICE_NANOS = 1_700_000_000L;

  private static void say(String text) {
    notice = text;
    noticeAt = System.nanoTime();
  }

  /** The notice to draw now, or null; {@link #noticeAlpha} fades it out over its last third. */
  static String notice() {
    String t = notice;
    return t != null && System.nanoTime() - noticeAt <= NOTICE_NANOS ? t : null;
  }

  static float noticeAlpha() {
    float left = 1.0F - (System.nanoTime() - noticeAt) / (float) NOTICE_NANOS;
    return clamp(left * 3.0F, 0.0F, 1.0F);
  }

  /** One recommended action. */
  static final class Mark {
    String cmd;
    float p = -1.0F;
    String uuid;
    /** The win rate if the action is taken, as text (version 19), or null: not known (yet). */
    String win;
    /** What the search has to do with the mark (version 26: {@code wait}, {@code done}, {@code moved}), or null. */
    String pip;
  }

  /** The agent's payload ({@code adv}), immutable once parsed. */
  static final class Payload {
    long seq;
    boolean auto;
    /** The agent no longer follows the game: its lines are the panel, whoever the key says plays. */
    boolean lost;
    String screen = "";
    int floor = -1;
    List<String> hand;
    /** What the agent has of the search-backed suggestions (version 23), or null: none set up. */
    String search;
    final List<Mark> marks = new ArrayList<>();
    List<HudOverlay.Line> lines;
    /** The run's last rooms ({@link LogPanel}; version 14), or null. */
    LogPanel log;
    /** How to draw the deck panel ({@link DeckPanel}; version 15), or null: none. */
    DeckPanel.Style deck;
    final Color color = new Color(0.36F, 1.0F, 0.48F, 1.0F);
    final Color alt = new Color(0.36F, 1.0F, 0.48F, 1.0F);
    /** The colour of the win rate if an option is taken (the marks' second label, the panel's {@code win} segments). */
    final Color win = new Color(0.435F, 0.765F, 1.0F, 1.0F);
    /** The colour of the label of a move the search chose and the network did not (a mark's {@code pip} {@code moved}). */
    final Color found = new Color(1.0F, 0.73F, 0.26F, 1.0F);
    float glow = 1.0F;
    float altGlow = 0.45F;
    float pulse = 1.6F;
    boolean labels = true;
    boolean topLabel = true;
  }

  /** A resolved mark: a card (glow) or a box (reticle), with its label. */
  static final class Spot {
    AbstractCard card;
    float cx, cy, w, h;
    int rank;
    boolean target;
    float p;
    String win;
    String pip;
    /** A target's spot: the card or the box it is the target of (the same mark's). */
    Spot source;
    /** A mark with a target: what it does at its card or box ({@code play}, {@code potion use}). Marks alike there,
     * with different targets, are one label ({@link #combine}). */
    String act;
    /** The first spot at the same card or box (itself when it is the first): the labels there stack from its count. */
    Spot at;
    /** The spot whose label speaks for this one too: itself, or a better-ranked mark of the same card or potion at
     * another target (the label names each target's own probability: {@link #split}). */
    Spot group;
    int rows;  // (render's scratch: the label rows drawn at this spot so far)
  }

  /**
   * The cards used so far ({@link #receiveCardUsed}): how many, and of the last {@link #USED_KEPT} the uuids and the
   * turn each was used in (version 22: the turns, and forty kept where there were twelve; a player who clicks faster
   * than the game resolves has more than twelve cards behind one still state, and END TURN among them).
   */
  static final int USED_KEPT = 40;
  private static int used;
  private static final ArrayList<String> usedLast = new ArrayList<>();
  private static final ArrayList<Integer> usedTurns = new ArrayList<>();
  /**
   * The monster each used card was aimed at ({@link UsedTargetPatch}: its index among the room's monsters, -1 for
   * none), counted by itself ({@code aimed}): reported only while it has counted the cards {@link #receiveCardUsed}
   * has.
   */
  private static int aimed;
  private static final ArrayList<Integer> usedTargets = new ArrayList<>();

  /**
   * The frames drawn since the launch and how many of them took longer than each of {@link #FRAME_MS} milliseconds
   * (version 22, {@code selfsts.frames}): what the game's own loop did, for a report of a picture that is not smooth
   * (a frame late for the display's refresh shows here; frames shown unevenly by the display do not).
   */
  static final float[] FRAME_MS = {10.0F, 20.0F, 35.0F, 70.0F};
  private static long frameAt;
  private static long frames;
  private static final long[] framesOver = new long[FRAME_MS.length];
  private static float frameMax;

  private static volatile Payload latest;
  private static volatile long receivedAt;
  private static long shownSeq = -1;
  private static long reference;
  private static boolean referenceSet;
  private static long visibleSince;
  private static boolean visible;
  private static boolean broken;
  private static boolean warned;
  private static final ArrayList<Spot> spots = new ArrayList<>();
  private static final IdentityHashMap<AbstractCard, Spot> cardSpots = new IdentityHashMap<>();
  private static final Color scratch = new Color();

  static void initialize() {
    String k = System.getProperty(KEY_PROPERTY);
    if (k != null && !k.trim().isEmpty()) {
      int code = Input.Keys.valueOf(k.trim());
      if (code > 0) {
        key = code;
        keyName = k.trim();
      } else {
        System.err.println("selfsts advisor: unknown key " + k + ", using P");
      }
    }
    k = System.getProperty(LOG_KEY_PROPERTY);
    if (k != null && !k.trim().isEmpty()) {
      int code = Input.Keys.valueOf(k.trim());
      if (code > 0) {
        logKey = code;
        logKeyName = k.trim();
      } else {
        System.err.println("selfsts advisor: unknown key " + k + ", using L");
      }
    }
    k = System.getProperty(DECK_KEY_PROPERTY);
    if (k != null && !k.trim().isEmpty()) {
      int code = Input.Keys.valueOf(k.trim());
      if (code > 0) {
        deckKey = code;
        deckKeyName = k.trim();
      } else {
        System.err.println("selfsts advisor: unknown key " + k + ", using C");
      }
    }
    k = System.getProperty(SEARCH_KEY_PROPERTY);
    if (k != null && !k.trim().isEmpty()) {
      int code = Input.Keys.valueOf(k.trim());
      if (code > 0) {
        searchKey = code;
        searchKeyName = k.trim();
      } else {
        System.err.println("selfsts advisor: unknown key " + k + ", using T");
      }
    }
    k = System.getProperty(HINTS_KEY_PROPERTY);
    if (k != null && !k.trim().isEmpty()) {
      int code = Input.Keys.valueOf(k.trim());
      if (code > 0) {
        hintsKey = code;
        hintsKeyName = k.trim();
      } else {
        System.err.println("selfsts advisor: unknown key " + k + ", using H");
      }
    }
    k = System.getProperty(PANEL_KEY_PROPERTY);
    if (k != null && !k.trim().isEmpty()) {
      int code = Input.Keys.valueOf(k.trim());
      if (code > 0) {
        panelKey = code;
        panelKeyName = k.trim();
      } else {
        System.err.println("selfsts advisor: unknown key " + k + ", using O");
      }
    }
    k = System.getProperty(KEYS_KEY_PROPERTY);
    if (k != null && !k.trim().isEmpty()) {
      int code = Input.Keys.valueOf(k.trim());
      if (code > 0) {
        keysKey = code;
        keysKeyName = k.trim();
      } else {
        System.err.println("selfsts advisor: unknown key " + k + ", using K");
      }
    }
  }

  /** How to draw the deck panel (the latest payload's {@code deck}), or null: none sent, hidden by its key, or no agent. */
  static DeckPanel.Style deck() {
    Payload p = latest;
    return p == null || !deckShown || !live() ? null : p.deck;
  }

  /** The log panel to draw (the latest payload's {@code log}), or null: none sent, hidden by its key, or no agent. */
  static LogPanel log() {
    Payload p = latest;
    return p == null || !logShown || !live() ? null : p.log;
  }

  /** A log payload as text ({@link LogPanel#parse}, {@link LogPanel#describe}), or null when it is not one (the check). */
  public static String logText(String json) {
    try {
      LogPanel p = LogPanel.parse(new com.google.gson.JsonParser().parse(json));
      return p == null ? null : p.describe();
    } catch (Exception e) {
      return null;
    }
  }

  /** The latest payload's log as text ({@link LogPanel#describe}), or null (the check). */
  public static String latestLogText() {
    Payload p = latest;
    return p == null || p.log == null ? null : p.log.describe();
  }

  /**
   * The latest payload as text (the check): {@code seq auto|advise screen floor=F hand=N | cmd p [uuid]; ... | lines=N
   * color=RRGGBBAA labels=B}.
   */
  public static String latestText() {
    Payload p = latest;
    if (p == null) {
      return null;
    }
    StringBuilder b = new StringBuilder();
    boolean wins = false;
    b.append(p.seq).append(' ').append(p.auto ? "auto" : "advise").append(' ').append(p.screen).append(" floor=").append(p.floor)
        .append(" hand=").append(p.hand == null ? -1 : p.hand.size()).append(" |");
    for (Mark m : p.marks) {
      b.append(' ').append(m.cmd).append(' ').append(m.p).append(m.uuid == null ? "" : " " + m.uuid)
          .append(m.win == null ? "" : " win=" + m.win).append(';');
      wins |= m.win != null;
    }
    b.append(" | lines=").append(p.lines == null ? 0 : p.lines.size()).append(" color=").append(p.color.toString())
        .append(" labels=").append(p.labels).append(wins ? " win=" + p.win.toString() : "").append(p.lost ? " lost" : "")
        .append(p.log == null ? "" : " log=" + p.log.rows.size())
        .append(p.deck == null ? "" : " deck[" + p.deck.describe() + "]");
    return b.toString();
  }

  /** One {@code adv} payload: kept as the latest when well-formed (false: malformed). */
  static boolean accept(JsonElement e) {
    try {
      JsonObject o = e.getAsJsonObject();
      Payload p = new Payload();
      p.seq = o.get("seq").getAsLong();
      p.auto = o.has("auto") && o.get("auto").getAsBoolean();
      p.lost = o.has("lost") && o.get("lost").getAsBoolean();
      if (o.has("screen")) {
        p.screen = o.get("screen").getAsString();
      }
      if (o.has("floor")) {
        p.floor = o.get("floor").getAsInt();
      }
      if (o.has("hand") && o.get("hand").isJsonArray()) {
        p.hand = new ArrayList<>();
        for (JsonElement h : o.getAsJsonArray("hand")) {
          p.hand.add(h.getAsString());
        }
      }
      if (o.has("search") && o.get("search").isJsonPrimitive()) {
        String st = o.get("search").getAsString();
        p.search = st.isEmpty() || st.length() > 12 ? null : st;
      }
      if (o.has("marks")) {
        for (JsonElement me : o.getAsJsonArray("marks")) {
          if (p.marks.size() >= MAX_MARKS) {
            break;
          }
          JsonObject mo = me.getAsJsonObject();
          Mark m = new Mark();
          m.cmd = mo.get("cmd").getAsString();
          if (m.cmd.length() > 40) {
            continue;
          }
          if (mo.has("p")) {
            m.p = mo.get("p").getAsFloat();
          }
          if (mo.has("uuid")) {
            m.uuid = mo.get("uuid").getAsString();
          }
          if (mo.has("win") && mo.get("win").isJsonPrimitive()) {  // (anything else costs the mark its win alone)
            String w = mo.get("win").getAsString();
            m.win = w.isEmpty() || w.length() > 12 ? null : w;
          }
          if (mo.has("pip") && mo.get("pip").isJsonPrimitive()) {
            String w = mo.get("pip").getAsString();
            m.pip = "wait".equals(w) || "done".equals(w) || "moved".equals(w) ? w : null;
          }
          p.marks.add(m);
        }
      }
      if (o.has("lines")) {
        p.lines = HudOverlay.parse(o);
      }
      if (o.has("log")) {
        p.log = LogPanel.parse(o.get("log"));
      }
      if (o.has("deck")) {
        p.deck = DeckPanel.Style.parse(o.get("deck"));
      }
      if (o.has("style")) {
        JsonObject s = o.getAsJsonObject("style");
        if (s.has("color")) {
          p.color.set(Color.valueOf(s.get("color").getAsString()));
        }
        p.alt.set(s.has("alt") ? Color.valueOf(s.get("alt").getAsString()) : p.color);
        if (s.has("win")) {
          p.win.set(Color.valueOf(s.get("win").getAsString()));
        }
        if (s.has("search")) {
          p.found.set(Color.valueOf(s.get("search").getAsString()));
        }
        if (s.has("glow")) {
          p.glow = clamp(s.get("glow").getAsFloat(), 0.0F, 3.0F);
        }
        if (s.has("alt_glow")) {
          p.altGlow = clamp(s.get("alt_glow").getAsFloat(), 0.0F, 3.0F);
        }
        if (s.has("pulse")) {
          p.pulse = clamp(s.get("pulse").getAsFloat(), 0.2F, 20.0F);
        }
        if (s.has("labels")) {
          p.labels = s.get("labels").getAsBoolean();
        }
        if (s.has("top_label")) {
          p.topLabel = s.get("top_label").getAsBoolean();
        }
      }
      latest = p;
      receivedAt = System.nanoTime();
      return true;
    } catch (Exception ex) {
      return false;
    }
  }

  private static float clamp(float v, float lo, float hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  /** The advisor's colour (the panel's {@code adv} segments). */
  static Color color() {
    Payload p = latest;
    return p == null ? Settings.GREEN_TEXT_COLOR : p.color;
  }

  private static final Color WIN = new Color(0.435F, 0.765F, 1.0F, 1.0F);

  /** The colour of the win rate if an option is taken (the panel's {@code win} segments). */
  static Color winColor() {
    Payload p = latest;
    return p == null ? WIN : p.win;
  }

  /** Whether an agent that knows the advisor is feeding the overlay (a payload within {@link #STALE_NANOS}). */
  static boolean live() {
    return latest != null && System.nanoTime() - receivedAt <= STALE_NANOS;
  }

  /**
   * The advisor panel's lines: the mode (this class's own flag, so the key answers at once), then the agent's lines
   * while its payload is of the same mode; once the agent has lost track, its lines alone. Null when no agent feeds
   * the advisor; empty when the panel is hidden by its key (the lost-track notice is shown all the same).
   */
  static List<HudOverlay.Line> panel() {
    Payload p = latest;
    if (p == null || !live()) {
      return null;
    }
    if (p.lost && p.lines != null) {
      return p.lines;  // (the key still flips the flag, but nothing plays: the panel must not say autoplay)
    }
    List<HudOverlay.Line> out = new ArrayList<>();
    if (!panelShown) {
      return out;
    }
    // The title names no key (version 21: the list of keys has its own key, {@link #keys}); it says when the
    // suggestions are hidden, which the panel's missing lines alone would not tell from a decision with none.
    HudOverlay.Line title = new HudOverlay.Line();
    title.texts.add(autoplay ? "Autoplay" : "You play");
    title.colors.add(autoplay ? "title" : "adv");
    if (!autoplay && !hintsShown) {
      title.texts.add("   suggestions hidden");
      title.colors.add("dim");
    }
    out.add(title);
    if (p.lines != null && p.auto == autoplay && (autoplay || hintsShown)) {
      out.addAll(p.lines);
    }
    return out;
  }

  /**
   * The list of this overlay's keys while its key has it shown ({@link #keysShown}; drawn by {@link HudOverlay}): a
   * row per key, its name and what it does as things stand. Null when the list is not shown or no agent feeds the
   * advisor (the keys then do nothing).
   */
  static List<String[]> keys() {
    if (!keysShown || latest == null || !live()) {
      return null;
    }
    List<String[]> rows = new ArrayList<>();
    rows.add(new String[] {hintsKeyName, hintsShown ? "Hide the suggestions" : "Show the suggestions"});
    rows.add(new String[] {keyName, autoplay ? "Take the run over from the network" : "Hand the run to the network"});
    String search = latest.search;
    rows.add(new String[] {searchKeyName, search == null ? "Search-backed suggestions: not set up"
        : "failed".equals(search) ? "Search-backed suggestions: failed to start"
        : searchOn ? "Turn the search-backed suggestions off" + ("loading".equals(search) ? " (loading)" : "")
        : "Turn the search-backed suggestions on"});
    rows.add(new String[] {panelKeyName, (panelShown ? "Hide" : "Show") + " the list of options"});
    rows.add(new String[] {deckKeyName, (deckShown ? "Hide" : "Show") + " the deck"});
    rows.add(new String[] {logKeyName, (logShown ? "Hide" : "Show") + " the log of the last rooms"});
    rows.add(new String[] {keysKeyName, "Close this list"});
    return rows;
  }

  /**
   * Every card the game uses ({@code AbstractPlayer.useCard}: a click's, a command's, and the cards another card
   * plays), in order: {@code selfsts.played} is their count and the last few uuids, so the agent reads which hand card
   * a click played from the cards used since the message before (the first of them). The state alone does not say
   * once the play ended the fight, or between identical cards.
   */
  @Override
  public void receiveCardUsed(AbstractCard c) {
    used++;
    usedLast.add(c == null ? "" : c.uuid.toString());
    usedTurns.add(GameActionManager.turn);
    if (usedLast.size() > USED_KEPT) {
      usedLast.remove(0);
      usedTurns.remove(0);
    }
  }

  /** A card is about to be used at {@code monster} (null: at none): {@link UsedTargetPatch}. */
  static void noteTarget(AbstractMonster monster) {
    int i = -1;
    try {
      if (monster != null && AbstractDungeon.getMonsters() != null) {
        i = AbstractDungeon.getMonsters().monsters.indexOf(monster);
      }
    } catch (RuntimeException e) {
      i = -1;
    }
    aimed++;
    usedTargets.add(i);
    if (usedTargets.size() > USED_KEPT) {
      usedTargets.remove(0);
    }
  }

  /**
   * {@code selfsts.played}: {@code {"n": the cards used so far, "last": the uuids of the last few, oldest first,
   * "turns": the turn each was used in, "targets": the monster each was aimed at (its index, -1 for none)}}.
   */
  static java.util.Map<String, Object> played() {
    java.util.LinkedHashMap<String, Object> m = new java.util.LinkedHashMap<>();
    m.put("n", used);
    m.put("last", new ArrayList<>(usedLast));
    m.put("turns", new ArrayList<>(usedTurns));
    if (aimed == used && usedTargets.size() == usedLast.size()) {
      m.put("targets", new ArrayList<>(usedTargets));
    }
    return m;
  }

  /**
   * {@code selfsts.frames}: {@code {"n": frames since the launch, "over": how many took longer than each of "ms",
   * "max": the longest since the message before, in ms, "dump": the longest build of a message since then
   * ({@link DumpTimePatch}), in ms}}.
   */
  static java.util.Map<String, Object> frames() {
    java.util.LinkedHashMap<String, Object> m = new java.util.LinkedHashMap<>();
    ArrayList<Object> ms = new ArrayList<>();
    ArrayList<Object> over = new ArrayList<>();
    for (int i = 0; i < FRAME_MS.length; i++) {
      ms.add((int) FRAME_MS[i]);
      over.add(framesOver[i]);
    }
    m.put("n", frames);
    m.put("ms", ms);
    m.put("over", over);
    m.put("max", Math.round(frameMax * 10.0F) / 10.0F);
    frameMax = 0.0F;
    // (the message being built is not in it yet: the longest of the builds before it since the last message)
    m.put("dump", Math.round(DumpTimePatch.max * 10.0F) / 10.0F);
    DumpTimePatch.max = 0.0F;
    return m;
  }

  /** Whether the game's start in controller mode was undone (once a launch). */
  private static boolean mouseFirst;

  /**
   * The game starts in controller mode whenever a controller is plugged in (CInputHelper.initializeIfAble: Steam's
   * virtual pads count), and leaves it at the first mouse click. In that mode the cursor is hidden and a room puts
   * the pointer back on an event's option whenever none is hovered. A run here starts by itself, so the first click
   * a human makes is at Neow: until it, no cursor, and the option's highlight going off and on with every move of the
   * mouse. Once, when the game has set its controllers up, the mode is left the way the game's own first click leaves
   * it (InputHelper.leaveControllerMode); a controller's button, stick or d-pad enters it again, as in the game.
   */
  private static void mouseFirst() {
    if (mouseFirst || CInputHelper.listener == null) {  // (the listener is made as the controllers are set up)
      return;
    }
    mouseFirst = true;
    if (!Settings.isControllerMode) {
      return;
    }
    try {
      java.lang.reflect.Method leave = InputHelper.class.getDeclaredMethod("leaveControllerMode");
      leave.setAccessible(true);
      leave.invoke(null);
    } catch (ReflectiveOperationException | RuntimeException e) {  // (another build of the game: the mode's two flags)
      Settings.isControllerMode = false;
      GameCursor.hidden = false;
    }
  }

  /** The hotkey, and this frame's marks (resolved here, drawn by {@link #cardGlow} and {@link #render}). */
  @Override
  public void receivePostUpdate() {
    long now = System.nanoTime();
    if (frameAt != 0L) {
      float ms = (now - frameAt) / 1.0e6F;
      frames++;
      frameMax = Math.max(frameMax, ms);
      for (int i = 0; i < FRAME_MS.length; i++) {
        if (ms > FRAME_MS[i]) {
          framesOver[i]++;
        }
      }
    }
    frameAt = now;
    mouseFirst();
    spots.clear();
    cardSpots.clear();
    if (broken) {
      return;
    }
    try {
      boolean inRun = CardCrawlGame.mode == CardCrawlGame.GameMode.GAMEPLAY && AbstractDungeon.player != null
          && CardCrawlGame.dungeon != null && AbstractDungeon.currMapNode != null;
      if (inRun && live() && Gdx.input.isKeyJustPressed(key)) {
        autoplay = !autoplay;
        say(autoplay ? "The network plays" : "You play");
      }
      if (inRun && live() && Gdx.input.isKeyJustPressed(logKey)) {
        logShown = !logShown;
      }
      if (inRun && live() && Gdx.input.isKeyJustPressed(deckKey)) {
        deckShown = !deckShown;
      }
      if (inRun && live() && Gdx.input.isKeyJustPressed(hintsKey)) {
        hintsShown = !hintsShown;  // (no notice: the marks going or coming say it; the user, 2026-12-05)
      }
      if (inRun && live() && Gdx.input.isKeyJustPressed(searchKey)) {
        Payload q = latest;
        String search = q == null ? null : q.search;
        if (search == null) {
          say("Search-backed suggestions are not set up");
        } else if ("failed".equals(search)) {
          searchOn = false;
          say("Search-backed suggestions failed to start");
        } else {
          searchOn = !searchOn;
          say(searchOn ? "Search-backed suggestions on" : "Search-backed suggestions off");
        }
      }
      if (inRun && live() && Gdx.input.isKeyJustPressed(panelKey)) {
        panelShown = !panelShown;
      }
      if (inRun && live() && (Gdx.input.isKeyJustPressed(keysKey) || Gdx.input.isKeyJustPressed(Input.Keys.F1))) {
        keysShown = !keysShown;
      }
      Payload p = latest;
      if (!inRun || p == null || !live() || p.marks.isEmpty() || p.auto || autoplay) {
        visible = false;
        return;
      }
      long print = fingerprint();
      if (p.seq != shownSeq) {
        shownSeq = p.seq;
        referenceSet = false;
        visible = false;
      }
      // The reference is the state the payload is of: taken the first frame the game shows the payload's screen,
      // hints hidden or not. (Taken when the hints were next shown, a payload that came while they were hidden was
      // tied to whatever was up at the key: the deck opened over a campfire, and no mark once it was closed. The
      // user's run of 2026-12-05.)
      boolean stands = stands(p);
      if (!referenceSet && stands) {
        reference = print;
        referenceSet = true;
      }
      if (!hintsShown || !referenceSet || print != reference || !stands) {
        visible = false;
        return;
      }
      resolve(p);
      combine();
      if (!visible) {
        visible = true;
        visibleSince = System.nanoTime();
      }
    } catch (Throwable e) {
      spots.clear();
      cardSpots.clear();
      visible = false;
      if (!warned) {  // (once: a state this frame's reads do not expect hides the marks, never the game)
        warned = true;
        System.err.println("selfsts advisor: no marks this frame after " + e);
        e.printStackTrace();
      }
    }
  }

  /** What the overlay shows of the latest payload ({@code selfsts.marks}: the agent's log, tests): its seq, whether the marks are drawn, how many. */
  static String shown() {
    Payload p = latest;
    if (p == null) {
      return null;
    }
    return "seq=" + p.seq + " visible=" + visible + " spots=" + spots.size() + " cards=" + cardSpots.size()
        + " log=" + HudOverlay.logDrawn + " deck=" + HudOverlay.deckDrawn + (broken ? " broken" : "");
  }

  /**
   * Whether the game stood still when CommunicationMod built its message ({@code selfsts.idle}): no fade, and in a
   * fight with no screen up the action manager waiting on the user with nothing queued. A state reported while a
   * click still resolves explains nothing to the agent yet.
   */
  static boolean idle() {
    try {
      if (AbstractDungeon.isFadingOut || AbstractDungeon.isFadingIn) {
        return false;
      }
      AbstractRoom room = AbstractDungeon.currMapNode == null ? null : AbstractDungeon.getCurrRoom();
      if (room == null || room.phase != AbstractRoom.RoomPhase.COMBAT || AbstractDungeon.isScreenUp) {
        return true;
      }
      GameActionManager am = AbstractDungeon.actionManager;
      return am.phase == GameActionManager.Phase.WAITING_ON_USER && am.actions.isEmpty() && am.cardQueue.isEmpty()
          && am.preTurnActions.isEmpty();
    } catch (Throwable e) {
      return true;
    }
  }

  /**
   * At a card grid's confirm step (an upgrade's or a transform's preview, a removal's), the grid index of the card
   * picked ({@code selfsts.grid_pick}; the screen's {@code hoveredCard}, which stays the picked card while the
   * confirm is up: J:screens/select/GridCardSelectScreen.java:148-178); null elsewhere. Among identical cards the
   * state does not say which copy was clicked, and an upgrade changes that copy in place.
   */
  static Integer gridPick() {
    try {
      if (!AbstractDungeon.isScreenUp || AbstractDungeon.screen != AbstractDungeon.CurrentScreen.GRID
          || !AbstractDungeon.gridSelectScreen.confirmScreenUp) {
        return null;
      }
      Object hovered = ReflectionHacks.getPrivate(AbstractDungeon.gridSelectScreen, GridCardSelectScreen.class, "hoveredCard");
      int i = hovered == null ? -1 : ChoiceScreenUtils.getGridScreenCards().indexOf(hovered);
      return i < 0 ? null : i;
    } catch (Throwable e) {
      return null;
    }
  }

  /** Whether the game stands where the payload was computed (class docs). */
  private static boolean stands(Payload p) {
    if (AbstractDungeon.isFadingOut || AbstractDungeon.isFadingIn) {
      return false;
    }
    if (!ChoiceScreenUtils.getCurrentChoiceType().name().equals(p.screen)) {
      return false;
    }
    if (p.floor >= 0 && p.floor != AbstractDungeon.floorNum) {
      return false;
    }
    AbstractPlayer pl = AbstractDungeon.player;
    AbstractRoom room = AbstractDungeon.getCurrRoom();
    boolean combat = room != null && room.phase == AbstractRoom.RoomPhase.COMBAT;
    if (combat && p.hand != null) {
      ArrayList<AbstractCard> hand = pl.hand.group;
      if (hand.size() != p.hand.size()) {
        return false;
      }
      for (int i = 0; i < hand.size(); i++) {
        if (!hand.get(i).uuid.toString().equals(p.hand.get(i))) {
          return false;
        }
      }
    }
    if (combat && !AbstractDungeon.isScreenUp) {
      GameActionManager am = AbstractDungeon.actionManager;
      if (am.phase != GameActionManager.Phase.WAITING_ON_USER || !am.actions.isEmpty() || !am.cardQueue.isEmpty()
          || am.turnHasEnded || pl.endTurnQueued || pl.isEndingTurn) {
        return false;
      }
    }
    return true;
  }

  /** A hash of what a click changes: the marks hide while it differs from the one taken at the payload's arrival. */
  private static long fingerprint() {
    long h = 17;
    AbstractPlayer pl = AbstractDungeon.player;
    h = h * 31 + AbstractDungeon.floorNum;
    h = h * 31 + ChoiceScreenUtils.getCurrentChoiceType().ordinal();
    h = h * 31 + pl.gold;
    h = h * 31 + pl.currentHealth;
    for (AbstractPotion po : pl.potions) {
      h = h * 31 + po.ID.hashCode();
    }
    MapRoomNode node = AbstractDungeon.getCurrMapNode();
    if (node != null) {
      h = h * 31 + node.x * 64 + node.y;
    }
    AbstractRoom room = AbstractDungeon.getCurrRoom();
    if (room != null && room.phase == AbstractRoom.RoomPhase.COMBAT) {
      h = h * 31 + GameActionManager.turn;
      h = h * 31 + AbstractDungeon.actionManager.cardsPlayedThisTurn.size();
      h = h * 31 + EnergyPanel.totalCount;
      for (AbstractCard c : pl.hand.group) {
        h = h * 31 + c.uuid.hashCode();
      }
      if (room.monsters != null) {
        for (AbstractMonster m : room.monsters.monsters) {
          h = h * 31 + m.currentHealth;
        }
      }
      h = h * 31 + AbstractDungeon.handCardSelectScreen.selectedCards.group.size();
    }
    h = h * 31 + AbstractDungeon.combatRewardScreen.rewards.size();
    h = h * 31 + AbstractDungeon.gridSelectScreen.selectedCards.size();
    if (ChoiceScreenUtils.getCurrentChoiceType() == ChoiceScreenUtils.ChoiceType.EVENT) {
      for (LargeDialogOptionButton b : ChoiceScreenUtils.getActiveEventButtons()) {
        h = h * 31 + (b.msg == null ? 0 : b.msg.hashCode());
      }
    }
    return h;
  }

  private static void resolve(Payload p) {
    ChoiceScreenUtils.ChoiceType type = ChoiceScreenUtils.getCurrentChoiceType();
    for (int i = 0; i < p.marks.size(); i++) {
      try {
        resolveOne(p.marks.get(i), i, type);
      } catch (RuntimeException e) {
        // An index past the screen's list, a slot gone: nothing to mark.
      }
    }
  }

  private static Spot card(AbstractCard c, Mark m, int rank) {
    Spot s = new Spot();
    s.card = c;
    s.rank = rank;
    s.p = m.p;
    s.win = m.win;
    s.pip = m.pip;
    spots.add(s);
    Spot had = cardSpots.get(c);
    if (had == null || rank < had.rank) {
      cardSpots.put(c, s);
    }
    return s;
  }

  private static Spot box(float cx, float cy, float w, float h, Mark m, int rank, boolean target) {
    Spot s = new Spot();
    s.cx = cx;
    s.cy = cy;
    s.w = w;
    s.h = h;
    s.rank = rank;
    s.target = target;
    s.p = m.p;
    s.win = m.win;
    s.pip = m.pip;
    spots.add(s);
    return s;
  }

  private static Spot box(Hitbox hb, Mark m, int rank) {
    return hb == null ? null : box(hb.cX, hb.cY, hb.width, hb.height, m, rank, false);
  }

  /** The target of a mark whose card or box is {@code source}: {@code act} is what the mark does there. */
  private static void monster(int index, Mark m, int rank, Spot source, String act) {
    if (source != null) {
      source.act = act;
    }
    AbstractMonster mo = AbstractDungeon.getCurrRoom().monsters.monsters.get(index);
    box(mo.hb.cX, mo.hb.cY, mo.hb.width, mo.hb.height, m, rank, true).source = source;
  }

  private static boolean same(Spot a, Spot b) {
    return a.card != null ? a.card == b.card
        : b.card == null && Math.abs(a.cx - b.cx) < 1.0F && Math.abs(a.cy - b.cy) < 1.0F;
  }

  /**
   * The marks that are one card, or one potion, at different targets (a local change, 2026-12-04: their labels were
   * drawn one over the other): one label at the card or the slot, the first (best-ranked) mark's, naming each
   * target's own probability ({@link #split}; until 2026-12-05 their sum, which could stand above the number of the
   * card the network plays: it plays one card at one target, the single likeliest), and each target carries its own
   * while the player holds the card ({@link #render}). Other marks at one place (a potion's use and its discard) keep
   * a label each, stacked ({@code at}).
   */
  private static void combine() {
    for (int i = 0; i < spots.size(); i++) {
      Spot a = spots.get(i);
      if (a.target) {
        continue;
      }
      a.at = a;
      a.group = a;
      for (int j = 0; j < i; j++) {
        Spot b = spots.get(j);
        if (b.target || !same(a, b)) {
          continue;
        }
        if (a.at == a) {
          a.at = b.at;
        }
        if (a.act != null && a.act.equals(b.act) && b.group == b) {
          a.group = b;
          break;
        }
      }
    }
  }

  private static String percent(float p) {
    return Math.round(p * 100.0F) + "%";
  }

  /**
   * The probability label of the card or potion at {@code sp} ({@link #combine}'s group head): its own probability,
   * or, marked at several targets, each target's own in the order the monsters stand from left to right ({@code 30% /
   * 25%}), a dash for a monster that can be aimed at and is no marked target ({@code 30% / - / 25%}).
   */
  private static String split(Spot sp) {
    ArrayList<Spot> targets = new ArrayList<>();
    for (Spot t : spots) {
      if (t.target && t.source != null && t.source.group == sp && t.p >= 0.0F) {
        targets.add(t);
      }
    }
    if (targets.size() < 2) {
      return percent(sp.p);
    }
    targets.sort((x, y) -> Float.compare(x.cx, y.cx));
    ArrayList<AbstractMonster> standing = new ArrayList<>();
    try {
      for (AbstractMonster mo : AbstractDungeon.getCurrRoom().monsters.monsters) {
        if (!mo.isDeadOrEscaped()) {
          standing.add(mo);
        }
      }
      standing.sort((x, y) -> Float.compare(x.hb.cX, y.hb.cX));
    } catch (RuntimeException e) {
      standing.clear();
    }
    StringBuilder b = new StringBuilder();
    int named = 0;
    for (AbstractMonster mo : standing) {
      Spot at = null;
      for (Spot t : targets) {
        if (Math.abs(t.cx - mo.hb.cX) < 1.0F) {
          at = t;
          break;
        }
      }
      named += at == null ? 0 : 1;
      b.append(b.length() == 0 ? "" : " / ").append(at == null ? "-" : percent(at.p));
    }
    if (named != targets.size()) {
      // (A target that is no standing monster: the marked targets alone, left to right.)
      b.setLength(0);
      for (Spot t : targets) {
        b.append(b.length() == 0 ? "" : " / ").append(percent(t.p));
      }
    }
    return b.toString();
  }

  /** The potion the player is aiming (its pop-up's Use clicked, the target not yet), or null. */
  private static AbstractPotion aimedPotion() {
    try {
      PotionPopUp ui = AbstractDungeon.topPanel == null ? null : AbstractDungeon.topPanel.potionUi;
      if (ui != null && ui.targetMode) {
        return (AbstractPotion) ReflectionHacks.getPrivate(ui, PotionPopUp.class, "potion");
      }
    } catch (RuntimeException e) {
      // (A game build without the field: the targets' own labels are not drawn for potions.)
    }
    return null;
  }

  @SuppressWarnings("unchecked")
  private static void resolveOne(Mark m, int rank, ChoiceScreenUtils.ChoiceType type) {
    String[] t = m.cmd.trim().split("\\s+");
    AbstractPlayer pl = AbstractDungeon.player;
    switch (t[0]) {
      case "play": {
        ArrayList<AbstractCard> hand = pl.hand.group;
        int h = Integer.parseInt(t[1]) - 1;
        AbstractCard c = h >= 0 && h < hand.size() ? hand.get(h) : null;
        if (m.uuid != null && (c == null || !m.uuid.equals(c.uuid.toString()))) {
          c = null;
          for (AbstractCard x : hand) {
            if (m.uuid.equals(x.uuid.toString())) {
              c = x;
            }
          }
        }
        if (c == null) {
          return;
        }
        Spot s = card(c, m, rank);
        if (t.length > 2) {
          monster(Integer.parseInt(t[2]), m, rank, s, "play");
        }
        return;
      }
      case "end":
        box((Hitbox) ReflectionHacks.getPrivate(AbstractDungeon.overlayMenu.endTurnButton, EndTurnButton.class, "hb"), m, rank);
        return;
      case "potion": {
        AbstractPotion po = pl.potions.get(Integer.parseInt(t[2]));
        // As wide as the bottle: the slots stand closer than their hitboxes are wide, and two neighbours' corners
        // would run into each other.
        Spot s = box(po.hb.cX, po.hb.cY, Math.min(po.hb.width, 40.0F * Settings.scale), po.hb.height, m, rank, false);
        if (t.length > 3) {
          monster(Integer.parseInt(t[3]), m, rank, s, "potion " + t[1]);
        }
        return;
      }
      case "proceed":
      case "confirm":
        if (type == ChoiceScreenUtils.ChoiceType.GRID) {
          box(AbstractDungeon.gridSelectScreen.confirmButton.hb, m, rank);
        } else if (type == ChoiceScreenUtils.ChoiceType.HAND_SELECT) {
          box(AbstractDungeon.handCardSelectScreen.button.hb, m, rank);
        } else {
          ProceedNow.now();  // (the button on screen and clickable as the mark comes, not a second later)
          box((Hitbox) ReflectionHacks.getPrivate(AbstractDungeon.overlayMenu.proceedButton, ProceedButton.class, "hb"), m, rank);
        }
        return;
      case "return":
      case "skip":
      case "cancel":
      case "leave":
        if (type == ChoiceScreenUtils.ChoiceType.CARD_REWARD) {
          SkipCardButton b = (SkipCardButton) ReflectionHacks.getPrivate(AbstractDungeon.cardRewardScreen, CardRewardScreen.class, "skipButton");
          box(b.hb, m, rank);
        } else if (type == ChoiceScreenUtils.ChoiceType.BOSS_REWARD) {
          MenuCancelButton b = (MenuCancelButton) ReflectionHacks.getPrivate(AbstractDungeon.bossRelicScreen, BossRelicSelectScreen.class, "cancelButton");
          box(b.hb, m, rank);
        } else {
          box(AbstractDungeon.overlayMenu.cancelButton.hb, m, rank);
        }
        return;
      case "choose":
        break;
      default:
        return;
    }
    int i = Integer.parseInt(t[1]);
    AbstractRoom room = AbstractDungeon.getCurrRoom();
    switch (type) {
      case EVENT: {
        ArrayList<LargeDialogOptionButton> buttons = ChoiceScreenUtils.getActiveEventButtons();
        if (i < buttons.size()) {
          box(buttons.get(i).hb, m, rank);
        }
        return;
      }
      case CHEST: {
        AbstractChest chest = room instanceof TreasureRoomBoss ? ((TreasureRoomBoss) room).chest
            : room instanceof TreasureRoom ? ((TreasureRoom) room).chest : null;
        if (chest != null) {
          box((Hitbox) ReflectionHacks.getPrivate(chest, AbstractChest.class, "hb"), m, rank);
        }
        return;
      }
      case SHOP_ROOM:
        box(((ShopRoom) room).merchant.hb, m, rank);
        return;
      case REST: {
        ArrayList<AbstractCampfireOption> buttons = (ArrayList<AbstractCampfireOption>) ReflectionHacks.getPrivate(
            ((RestRoom) room).campfireUI, CampfireUI.class, "buttons");
        int k = 0;
        for (AbstractCampfireOption b : buttons) {
          if (b.usable && k++ == i) {
            box(b.hb, m, rank);
          }
        }
        return;
      }
      case CARD_REWARD: {
        ArrayList<AbstractCard> cards = AbstractDungeon.cardRewardScreen.rewardGroup;
        if (i < cards.size()) {
          card(cards.get(i), m, rank);
        } else {
          SingingBowlButton b = (SingingBowlButton) ReflectionHacks.getPrivate(AbstractDungeon.cardRewardScreen, CardRewardScreen.class, "bowlButton");
          box(b.hb, m, rank);
        }
        return;
      }
      case COMBAT_REWARD:
        box(AbstractDungeon.combatRewardScreen.rewards.get(i).hb, m, rank);
        return;
      case MAP:
        if (ChoiceScreenUtils.bossNodeAvailable()) {
          box(AbstractDungeon.dungeonMapScreen.map.bossHb, m, rank);
        } else {
          box(ChoiceScreenUtils.getMapScreenNodeChoices().get(i).hb, m, rank);
        }
        return;
      case BOSS_REWARD:
        box(AbstractDungeon.bossRelicScreen.relics.get(i).hb, m, rank);
        return;
      case SHOP_SCREEN: {
        // CommunicationMod's getAvailableShopItems: the purge, then every affordable card, relic and potion.
        ShopScreen screen = AbstractDungeon.shopScreen;
        int k = 0;
        if (screen.purgeAvailable && pl.gold >= ShopScreen.actualPurgeCost) {
          if (k++ == i) {
            float x = (Float) ReflectionHacks.getPrivate(screen, ShopScreen.class, "purgeCardX");
            float y = (Float) ReflectionHacks.getPrivate(screen, ShopScreen.class, "purgeCardY");
            box(x, y, AbstractCard.IMG_WIDTH * 0.75F, AbstractCard.IMG_HEIGHT * 0.75F, m, rank, false);
            return;
          }
        }
        for (AbstractCard c : ChoiceScreenUtils.getShopScreenCards()) {
          if (c.price <= pl.gold && k++ == i) {
            card(c, m, rank);
            return;
          }
        }
        for (StoreRelic r : ChoiceScreenUtils.getShopScreenRelics()) {
          if (r.price <= pl.gold && k++ == i) {
            box(r.relic.hb, m, rank);
            return;
          }
        }
        for (StorePotion po : ChoiceScreenUtils.getShopScreenPotions()) {
          if (po.price <= pl.gold && k++ == i) {
            box(po.potion.hb, m, rank);
            return;
          }
        }
        return;
      }
      case GRID:
        card(ChoiceScreenUtils.getGridScreenCards().get(i), m, rank);
        return;
      case HAND_SELECT:
        card(pl.hand.group.get(i), m, rank);
        return;
      default:
    }
  }

  /** The marks' fade-in since they last became visible, 0 to 1. */
  private static float fade() {
    float t = (System.nanoTime() - visibleSince) / 1e9F / FADE_SECONDS;
    t = clamp(t, 0.0F, 1.0F);
    return t * t * (3.0F - 2.0F * t);
  }

  /** The pulse's phase in [0, 1). */
  private static float phase(Payload p) {
    double period = p.pulse * 1e9;
    return (float) ((System.nanoTime() % (long) period) / period);
  }

  /**
   * The glow behind a marked card ({@link CardGlowPatch}: before the card's own glow and image): the card's
   * silhouette, additive, in the advisor's colour, as a steady rim, a wider soft one and a ring that expands and
   * fades once a pulse. The batch's blend function and colour are restored.
   */
  static void cardGlow(AbstractCard c, SpriteBatch sb) {
    if (broken || !visible || cardSpots.isEmpty()) {
      return;
    }
    Spot s = cardSpots.get(c);
    Payload p = latest;
    if (s == null || p == null) {
      return;
    }
    float before = sb.getPackedColor();
    try {
      TextureAtlas.AtlasRegion img = c.type == AbstractCard.CardType.ATTACK ? ImageMaster.CARD_ATTACK_BG_SILHOUETTE
          : c.type == AbstractCard.CardType.POWER ? ImageMaster.CARD_POWER_BG_SILHOUETTE : ImageMaster.CARD_SKILL_BG_SILHOUETTE;
      Color col = s.rank == 0 ? p.color : p.alt;
      float strength = (s.rank == 0 ? p.glow : p.altGlow) * fade();
      sb.setBlendFunction(770, 1);
      float ph = phase(p);
      float breathe = 0.85F + 0.15F * (float) Math.sin(ph * 2.0 * Math.PI);
      silhouette(sb, img, c, 1.045F, col, 0.55F * strength * breathe);
      silhouette(sb, img, c, 1.085F, col, 0.22F * strength * breathe);
      if (s.rank == 0) {
        float grow = 1.0F - (1.0F - ph) * (1.0F - ph);
        silhouette(sb, img, c, 1.05F + 0.11F * grow, col, 0.40F * strength * (1.0F - ph));
      }
      sb.setBlendFunction(770, 771);
      sb.setColor(before);
    } catch (Throwable e) {
      broken = true;
      sb.setBlendFunction(770, 771);
      sb.setColor(before);
      System.err.println("selfsts advisor: the drawing is off after " + e);
    }
  }

  private static void silhouette(SpriteBatch sb, TextureAtlas.AtlasRegion img, AbstractCard c, float scale, Color col, float alpha) {
    sb.setColor(col.r, col.g, col.b, clamp(alpha, 0.0F, 1.0F));
    float k = c.drawScale * Settings.scale * scale;
    sb.draw(img, c.current_x + img.offsetX - img.originalWidth / 2.0F, c.current_y + img.offsetY - img.originalHeight / 2.0F,
        img.originalWidth / 2.0F - img.offsetX, img.originalHeight / 2.0F - img.offsetY, img.packedWidth, img.packedHeight,
        k, k, c.angle);
  }

  /** The reticles and labels, over the game ({@link HudOverlay}'s render hook; the fonts are the panel's). */
  static void render(SpriteBatch sb, BitmapFont header, BitmapFont text) {
    if (broken || !visible || spots.isEmpty()) {
      return;
    }
    Payload p = latest;
    if (p == null) {
      return;
    }
    try {
      float a = fade();
      float s = Settings.scale;
      float breathe = (float) Math.sin(phase(p) * 2.0 * Math.PI);
      // What the player holds: the card hovered, dragged or aimed, or the potion being aimed. While something is
      // held only its own targets are drawn, each with its own label (a card at two targets: `combine`).
      AbstractPlayer pl = AbstractDungeon.player;
      AbstractCard heldCard = pl == null ? null : pl.hoveredCard;
      AbstractPotion heldPotion = aimedPotion();
      boolean holding = heldCard != null || heldPotion != null;
      for (Spot sp : spots) {
        sp.rows = 0;
      }
      for (Spot sp : spots) {
        boolean mine = false;
        if (sp.target && holding) {
          Spot src = sp.source;
          mine = src != null && (src.card != null ? src.card == heldCard
              : heldPotion != null && Math.abs(heldPotion.hb.cX - src.cx) < 1.0F && Math.abs(heldPotion.hb.cY - src.cy) < 1.0F);
          if (!mine) {
            continue;
          }
        }
        Color col = sp.rank == 0 ? p.color : p.alt;
        float strength = clamp((sp.rank == 0 ? p.glow : p.altGlow) * a, 0.0F, 1.0F);
        if (sp.card == null) {
          float off = (sp.rank == 0 ? 3.0F * breathe : 0.0F) * s - 4.0F * s;
          reticle(sb, sp.cx, sp.cy, sp.w, sp.h, off, col, strength);
        }
        // The labels, stacked from the mark: the policy's probability, then the win rate if the action is taken (it
        // arrives a moment later, so it is the outer one: the probability never moves). A card or a potion marked at
        // several targets has one label, each target's own number (`split`); a target has its own while its card is
        // held.
        if (sp.target ? !mine : sp.group != sp) {
          continue;
        }
        boolean prob = sp.p >= 0.0F && !(sp.rank == 0 && !p.topLabel);
        // The search's pip stands in the first label, left of the number; a mark with no number has a label for the
        // pip alone (what the search says of the move is never left out).
        int pip = sp.pip == null ? 0 : "wait".equals(sp.pip) ? 1 : 2;
        String first = p.labels && prob ? (sp.target ? percent(sp.p) : split(sp)) : pip != 0 ? "" : null;
        String second = p.labels ? sp.win : null;
        if (first == null && second == null) {
          continue;
        }
        Color top = "moved".equals(sp.pip) ? p.found : col;
        BitmapFont font = sp.rank == 0 ? header : text;
        float row = font.getCapHeight() + 14.0F * s;
        float alpha = sp.rank == 0 ? a : 0.8F * a;
        Spot at = sp.target ? sp : sp.at;
        // A box at the top of the screen (the potions' slots): the labels go below it, where they are whole.
        boolean below = sp.card == null && !sp.target && sp.cy + sp.h / 2.0F + 20.0F * s + 1.5F * row > Settings.HEIGHT;
        for (int k = 0; k < 2; k++) {
          String label = k == 0 ? first : second;
          if (label == null) {
            continue;
          }
          int n = at.rows++;
          float lx, ly;
          if (sp.card != null) {
            float up = AbstractCard.IMG_HEIGHT * sp.card.drawScale / 2.0F + 18.0F * s + n * row;
            double rad = Math.toRadians(sp.card.angle);
            lx = sp.card.current_x - (float) Math.sin(rad) * up;
            ly = sp.card.current_y + (float) Math.cos(rad) * up;
          } else if (sp.target) {
            // Inside the box, under its top edge: above it is the monster's intent.
            lx = sp.cx;
            ly = sp.cy + sp.h / 2.0F - 6.0F * s - row / 2.0F - n * row;
          } else {
            lx = sp.cx;
            ly = below ? sp.cy - sp.h / 2.0F - 28.0F * s - n * row : sp.cy + sp.h / 2.0F + 20.0F * s + n * row;
          }
          label(sb, font, label, lx, ly, k == 1 ? p.win : top, alpha, k == 0 ? pip : 0, 0.75F + 0.25F * breathe);
        }
      }
    } catch (Throwable e) {
      broken = true;
      System.err.println("selfsts advisor: the drawing is off after " + e);
    }
  }

  /**
   * A label centred at {@code x}, {@code y}: {@code msg} in {@code col} on a dark box, with the search's pip left of
   * it ({@code pip} 1: a hollow diamond, drawn at {@code wait} of the label's alpha; 2: a full one; 0: none). An empty
   * {@code msg} is a box for the pip alone.
   */
  private static void label(SpriteBatch sb, BitmapFont font, String msg, float x, float y, Color col, float alpha, int pip,
      float wait) {
    float s = Settings.scale;
    float cap = font.getCapHeight();
    float tw = msg.isEmpty() ? 0.0F : FontHelper.getWidth(font, msg, 1.0F);
    float r = pip == 0 ? 0.0F : 0.42F * cap;  // (the diamond's corners: a little under the digits beside it)
    float lead = pip == 0 ? 0.0F : 2.0F * r + (msg.isEmpty() ? 0.0F : 6.0F * s);
    float w = tw + lead + 16.0F * s;
    float h = cap + 14.0F * s;
    sb.setColor(0.0F, 0.0F, 0.0F, 0.55F * alpha);
    sb.draw(ImageMaster.WHITE_SQUARE_IMG, x - w / 2.0F, y - h / 2.0F, w, h);
    scratch.set(col);
    scratch.a = alpha;
    if (!msg.isEmpty()) {
      FontHelper.renderFontCentered(sb, font, msg, x + lead / 2.0F, y, scratch);
    }
    if (pip == 0) {
      return;
    }
    float px = x - w / 2.0F + 8.0F * s + r;
    if (pip == 2) {
      sb.setColor(col.r, col.g, col.b, alpha);
      bar(sb, px, y, r * 1.4142F, r * 1.4142F, 45.0F);
    } else {
      float t = Math.max(1.5F, 2.0F * s);
      float in = r - t * 0.7071F;  // (the outline inside the full diamond's corners)
      float len = in * 1.4142F + t;
      sb.setColor(col.r, col.g, col.b, clamp(alpha * wait, 0.0F, 1.0F));
      bar(sb, px + in / 2.0F, y + in / 2.0F, len, t, -45.0F);
      bar(sb, px - in / 2.0F, y - in / 2.0F, len, t, -45.0F);
      bar(sb, px + in / 2.0F, y - in / 2.0F, len, t, 45.0F);
      bar(sb, px - in / 2.0F, y + in / 2.0F, len, t, 45.0F);
    }
  }

  /** A filled rectangle {@code len} by {@code thick} centred at {@code cx}, {@code cy}, turned by {@code angle} degrees. */
  private static void bar(SpriteBatch sb, float cx, float cy, float len, float thick, float angle) {
    Texture img = ImageMaster.WHITE_SQUARE_IMG;
    sb.draw(img, cx - len / 2.0F, cy - thick / 2.0F, len / 2.0F, thick / 2.0F, len, thick, 1.0F, 1.0F, angle, 0, 0,
        img.getWidth(), img.getHeight(), false, false);
  }

  /** The game's targeting reticle (J:core/AbstractCreature.java:881-887, 1131-1170) around a box, in {@code col}. */
  private static void reticle(SpriteBatch sb, float cx, float cy, float w, float h, float off, Color col, float alpha) {
    // The corners stay on the screen: a box at its edge (the potions' slots reach the top) keeps all four whole.
    float edge = 13.0F * Settings.scale;
    float left = Math.max(cx - w / 2.0F + off, edge);
    float right = Math.min(cx + w / 2.0F - off, Settings.WIDTH - edge);
    float top = Math.min(cy + h / 2.0F - off, Settings.HEIGHT - edge);
    float bottom = Math.max(cy - h / 2.0F + off, edge);
    corner(sb, left, top, false, false, col, alpha);
    corner(sb, right, top, true, false, col, alpha);
    corner(sb, left, bottom, false, true, col, alpha);
    corner(sb, right, bottom, true, true, col, alpha);
  }

  private static void corner(SpriteBatch sb, float x, float y, boolean flipX, boolean flipY, Color col, float alpha) {
    float s = Settings.scale;
    sb.setColor(0.0F, 0.0F, 0.0F, alpha / 4.0F);
    sb.draw(ImageMaster.RETICLE_CORNER, x - 18.0F + 4.0F * s, y - 18.0F - 4.0F * s, 18.0F, 18.0F, 36.0F, 36.0F, s, s, 0.0F, 0, 0,
        36, 36, flipX, flipY);
    sb.setColor(col.r, col.g, col.b, alpha);
    sb.draw(ImageMaster.RETICLE_CORNER, x - 18.0F, y - 18.0F, 18.0F, 18.0F, 36.0F, 36.0F, s, s, 0.0F, 0, 0, 36, 36, flipX, flipY);
  }
}
