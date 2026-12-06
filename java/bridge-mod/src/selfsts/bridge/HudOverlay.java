package selfsts.bridge;

import basemod.BaseMod;
import basemod.interfaces.RenderSubscriber;
import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.Texture;
import com.badlogic.gdx.graphics.g2d.BitmapFont;
import com.badlogic.gdx.graphics.g2d.SpriteBatch;
import com.badlogic.gdx.graphics.g2d.freetype.FreeTypeFontGenerator;
import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.CardGroup;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.events.AbstractImageEvent;
import com.megacrit.cardcrawl.helpers.FontHelper;
import com.megacrit.cardcrawl.helpers.Hitbox;
import com.megacrit.cardcrawl.helpers.ImageMaster;
import com.megacrit.cardcrawl.helpers.input.InputHelper;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;

/**
 * The HUD's overlay (version 5; 6 its larger text and steadier width; 7 its own fonts at that
 * size): the agent's stats in a small panel on the right of the game window, below the top bar, as
 * the bridge's agent sends them (python/sts_bridge/hud.py).
 *
 * <p><b>Render-only.</b> A BaseMod {@link RenderSubscriber} draws the panel after the dungeon and
 * before the tips: it reads {@code Settings}, the fonts and, in combat, the monsters' intent hitboxes
 * (to step out of their way), and writes nothing of the game's; it draws no random number and handles
 * no input. The channel is a daemon thread receiving UDP datagrams on 127.0.0.1 at the port of the
 * JVM's system property {@code selfsts.hud.port} (no property, no thread and no panel: the bridge
 * plays as before). It keeps only the latest well-formed payload; a malformed datagram is counted
 * and dropped. The panel greys after {@link #STALE_NANOS} without a datagram (the agent sends one
 * at least every 1.5 s while it runs) and disappears after {@link #HIDE_NANOS}.
 *
 * <p>The payload: {@code {"v": 1, "seq": n, "lines": [[[text, colour], ...], ...]}}, each line a list
 * of segments drawn left to right; the first line is the title. Colours: {@code title} and {@code
 * gold} ({@code Settings.GOLD_COLOR}), {@code text} ({@code CREAM_COLOR}), {@code good} ({@code
 * GREEN_TEXT_COLOR}), {@code bad} ({@code RED_TEXT_COLOR}), {@code dim} (grey), {@code adv} and {@code win} (the
 * advisor's colour and its win rates': {@link Advisor#color}, {@link Advisor#winColor}). The fonts are the
 * tips' faces and styles ({@code FontHelper.tipHeaderFont}, {@code tipBodyFont}) at {@link
 * #FONT_SCALE} times their size, rasterized for the panel at that size ({@link #makeFonts}: the
 * tips' own fonts scaled up drew jagged; if making them fails, those scaled are the fallback, their
 * scale restored after each frame), and the box the tips' parchment, scaled with {@code
 * Settings.scale} like the game's own. The box widens at once for a longer line but narrows
 * only after {@link #SHRINK_NANOS} of shorter ones: the text is left-aligned in a box anchored on
 * the right, so each change of width moves all of it.
 *
 * <p><b>The win-probability panel</b> (version 10; python/sts_bridge/wtrack.py): a datagram may carry {@code w}
 * ({@link WPanel}) instead of or beside {@code lines}; each kind is kept as its own latest, with its own age (greyed
 * after {@link #STALE_NANOS}, hidden after {@link #HIDE_NANOS}). Each steps down below a monster's intent it would
 * cover (where the panels stand: the last paragraph). A datagram with neither well-formed
 * is malformed (an older jar drops a {@code w}-only datagram that way: no panel, the run plays on).
 *
 * <p><b>The advisor</b> (version 13; {@link Advisor}): a datagram may also carry {@code adv}; its panel (who plays, the
 * network's suggestion) goes below the win-probability panel, and its marks on the game's UI are drawn from this
 * render hook with the panel's fonts. Its {@code log} (version 14; {@link LogPanel}), the run's last rooms, is a panel
 * of its own at the top left. Its {@code deck} (version 15; {@link DeckPanel}) turns on the deck panel: the player's
 * cards by name, read from the game's piles here ({@link #renderDeck}).
 *
 * <p><b>Where the panels stand since version 15</b> (the user, 2026-11-19: the right column is the deck panel's). The
 * left column, from below the relic row: the log panel, the win-probability panel under it, the advisor's panel under
 * that (each takes the top when the one above is not drawn: over a full screen the log panel is not). The right
 * column: the HUD's text panel (off unless the launch asks for it), then the deck panel where it is a column. The
 * deck panel as a band takes the room between the log panel and the window's right edge (or the HUD's panel).
 */
@SpireInitializer
public class HudOverlay implements RenderSubscriber {
  public static final String PORT_PROPERTY = "selfsts.hud.port";
  static final long STALE_NANOS = 4_000_000_000L;
  static final long HIDE_NANOS = 30_000_000_000L;
  static final long SHRINK_NANOS = 10_000_000_000L;
  /** The text's size against the tips' (version 6, the user: the tips' own size read small). */
  public static final float FONT_SCALE = 1.2F;
  static final int MAX_LINES = 8;
  static final int MAX_SEGMENTS = 12;
  static final int MAX_TEXT = 80;
  public static final Color DIM = new Color(0.62F, 0.62F, 0.62F, 1.0F);
  /** The agent's separator, and what is drawn instead when a font has no glyph for it. */
  static final char DOT = '\u00b7';
  static final char DOT_FALLBACK = '|';

  /** One line: its segments' texts and colour names. */
  static final class Line {
    final List<String> texts = new ArrayList<>();
    final List<String> colors = new ArrayList<>();
  }

  private static volatile List<Line> latest;
  private static volatile long receivedAt;
  /** The win-probability panel's latest payload ({@link WPanel}; version 10) and when it came. */
  private static volatile WPanel latestW;
  private static volatile long receivedWAt;
  /**
   * The run each of the two payloads came in ({@link #runSeed}; version 27): a panel is its run's, and is not drawn
   * over another. Before, the last run's win-probability panel stood greyed in the next run until it had been silent
   * for {@link #HIDE_NANOS}, half a minute (the user, 2026-12-06, of a run started from the main menu's advised panel
   * ten seconds after the last one's end: "the win tracker seems to be for the old game for a moment"; a run's own
   * panel begins at its first map screen).
   */
  private static volatile Long latestSeed;
  private static volatile Long latestWSeed;
  static volatile int malformed;
  private boolean broken;
  /**
   * The panel's fonts ({@link #makeFonts}), made on the render thread at the first frame drawn, for
   * the {@code Settings.scale} in {@link #fontsAt}; null before, and for good after a failure.
   */
  private BitmapFont headFont;
  private BitmapFont bodyFont;
  private final List<FreeTypeFontGenerator> generators = new ArrayList<>();
  private float fontsAt;
  private boolean fontsFailed;
  /** The deck panel's fonts ({@link #deckFont}): the body font at the panel's own sizes, by pixel size, with their generators. */
  private final java.util.HashMap<Integer, BitmapFont> deckFonts = new java.util.HashMap<>();
  /** The bold face at the deck panel's sizes ({@link #deckHeadFont}), by pixel size: the title's and an upgraded card's name's. */
  private final java.util.HashMap<Integer, BitmapFont> deckHeadFonts = new java.util.HashMap<>();
  private final List<FreeTypeFontGenerator> deckGenerators = new ArrayList<>();
  private boolean deckFontFailed;
  private final Color scratch = new Color();
  private final Color before = new Color();
  private final IdentityHashMap<BitmapFont, Boolean> dotOk = new IdentityHashMap<>();

  /**
   * {@code t} as {@code font} can draw it: the separator replaced when the font has no glyph for it
   * (the tip fonts are FreeType's incremental ones: {@code getGlyph} yields the font's missing glyph,
   * or null, for a character the face lacks). Checked once per font.
   */
  private String drawable(BitmapFont font, String t) {
    if (t.indexOf(DOT) < 0) {
      return t;
    }
    Boolean ok = dotOk.get(font);
    if (ok == null) {
      BitmapFont.Glyph g = font.getData().getGlyph(DOT);
      ok = g != null && g != font.getData().missingGlyph;
      dotOk.put(font, ok);
    }
    return ok ? t : t.replace(DOT, DOT_FALLBACK);
  }

  /**
   * CommunicationMod logs every message whole at INFO ({@code DataWriter}: the game's state as JSON, some 20 kB), and
   * ModTheSpire keeps everything the game prints in its log window's text for as long as the game runs. Under
   * autoplay that is a message a command; while a human plays the agent polls ten times a second, the log grows by
   * some 400 MB an hour, and after about 25 minutes the game's 1 GB heap is full: seconds of stutter (the garbage
   * collector), then CommunicationMod's writer dies of an OutOfMemoryError and the game answers the agent no more
   * (the user's run of 2026-12-04, floor 35). The two loggers are set to WARN: the agent's messages.ndjson holds
   * every message anyway. {@code -Dselfsts.messages.log=on} keeps the lines. (A local addition to the released mod.)
   */
  public static final String MESSAGES_LOG_PROPERTY = "selfsts.messages.log";

  private static void quietMessages() {
    if ("on".equalsIgnoreCase(System.getProperty(MESSAGES_LOG_PROPERTY, "off"))) {
      return;
    }
    try {
      org.apache.logging.log4j.core.config.Configurator.setLevel("communicationmod.DataWriter",
          org.apache.logging.log4j.Level.WARN);
      org.apache.logging.log4j.core.config.Configurator.setLevel("communicationmod.DataReader",
          org.apache.logging.log4j.Level.WARN);
    } catch (Throwable e) {  // (another logging setup: the lines stay, and so does the game)
      System.err.println("selfsts: CommunicationMod's message log is not quieted: " + e);
    }
  }

  /** ModTheSpire's entry: the listener and the render hook, when the bridge asked for a HUD. */
  public static void initialize() {
    quietMessages();
    String p = System.getProperty(PORT_PROPERTY);
    if (p == null || p.trim().isEmpty()) {
      return;
    }
    final int port;
    try {
      port = Integer.parseInt(p.trim());
    } catch (NumberFormatException e) {
      System.err.println("selfsts hud: bad port " + p);
      return;
    }
    if (port <= 0 || port > 65535) {
      return;
    }
    Thread t = new Thread(() -> listen(port), "selfsts-hud");
    t.setDaemon(true);
    t.start();
    BaseMod.subscribe(new HudOverlay());
    Advisor.initialize();
    BaseMod.subscribe(new Advisor());
  }

  /** The listener's loop on 127.0.0.1:{@code port} (its thread's; build.sh's check runs it too). */
  public static void listen(int port) {
    try (DatagramSocket s = new DatagramSocket(null)) {
      s.bind(new InetSocketAddress(InetAddress.getLoopbackAddress(), port));
      byte[] buf = new byte[65535];
      while (true) {
        DatagramPacket pk = new DatagramPacket(buf, buf.length);
        s.receive(pk);
        if (!accept(new String(pk.getData(), pk.getOffset(), pk.getLength(), StandardCharsets.UTF_8))) {
          malformed++;
        }
      }
    } catch (Exception e) {
      System.err.println("selfsts hud: the listener stopped: " + e);
    }
  }

  /** The latest payload as text, a line per panel line of {@code text|colour} segments (the check). */
  public static String latestText() {
    List<Line> lines = latest;
    if (lines == null) {
      return null;
    }
    StringBuilder b = new StringBuilder();
    for (Line l : lines) {
      for (int j = 0; j < l.texts.size(); j++) {
        b.append(j == 0 ? "" : ";").append(l.texts.get(j)).append('|').append(l.colors.get(j));
      }
      b.append('\n');
    }
    return b.toString();
  }

  /** The latest win-probability payload as text ({@link WPanel#describe}), or null (the check). */
  public static String latestWText() {
    WPanel w = latestW;
    return w == null ? null : w.describe();
  }

  /** The malformed datagrams dropped so far (the check). */
  public static int malformedCount() {
    return malformed;
  }

  /**
   * One datagram: its {@code lines} (the HUD's panel) and its {@code w} (the win-probability panel, version 10), each
   * kept as the latest of its kind when well-formed; false (malformed) when it holds neither well-formed.
   */
  static boolean accept(String json) {
    JsonObject o;
    try {
      o = new JsonParser().parse(json).getAsJsonObject();
    } catch (Exception e) {
      return false;
    }
    List<Line> lines = o.has("lines") ? parse(o) : null;
    WPanel w = o.has("w") ? WPanel.parse(o.get("w")) : null;
    boolean adv = o.has("adv") && Advisor.accept(o.get("adv"));
    boolean menu = o.has("menu") && AdvisedRun.accept(o.get("menu"));  // (version 24: the agent waits at the main menu)
    long now = System.nanoTime();
    if (lines != null) {
      latest = lines;
      latestSeed = runSeed();
      receivedAt = now;
    }
    if (w != null) {
      latestW = w;
      latestWSeed = runSeed();
      receivedWAt = now;
    }
    return lines != null || w != null || adv || menu;
  }

  /**
   * The seed of the run the game is in or was last in ({@code Settings.seed}: set when a run starts or is loaded, and
   * left as it is at the main menu), or null where there is none or no game to ask (build.sh's check: no libGDX
   * application, and the game's {@code Settings} is then not even loaded, its logging would open a file of its own in
   * the folder the check runs in).
   */
  static Long runSeed() {
    try {
      return Gdx.app == null ? null : Settings.seed;
    } catch (Throwable e) {
      return null;
    }
  }

  /** Whether a payload that came in the run of seed {@code seed} is of the run the game is in. */
  private static boolean ofThisRun(Long seed) {
    Long now = runSeed();
    return seed == null ? now == null : seed.equals(now);
  }

  /**
   * The panels' payloads dropped (the main menu's advised panel was clicked: {@link AdvisedRun}; what the last run
   * left is not the next one's, on whatever seed it is played).
   */
  static void forget() {
    latest = null;
    latestW = null;
  }

  /** The payload's lines, or null when it is not one (any exception: malformed). */
  static List<Line> parse(String json) {
    try {
      return parse(new JsonParser().parse(json).getAsJsonObject());
    } catch (Exception e) {
      return null;
    }
  }

  static List<Line> parse(JsonObject o) {
    try {
      JsonArray arr = o.getAsJsonArray("lines");
      if (arr == null) {
        return null;
      }
      List<Line> out = new ArrayList<>();
      for (JsonElement le : arr) {
        if (out.size() >= MAX_LINES) {
          break;
        }
        Line line = new Line();
        for (JsonElement se : le.getAsJsonArray()) {
          if (line.texts.size() >= MAX_SEGMENTS) {
            break;
          }
          JsonArray seg = se.getAsJsonArray();
          String text = seg.get(0).getAsString();
          if (text.length() > MAX_TEXT) {
            text = text.substring(0, MAX_TEXT);
          }
          // The tip fonts read libGDX colour markup: a bracket must be doubled to print.
          line.texts.add(text.replace("[", "[["));
          line.colors.add(seg.size() > 1 ? seg.get(1).getAsString() : "text");
        }
        out.add(line);
      }
      return out.isEmpty() ? null : out;
    } catch (Exception e) {
      return null;
    }
  }

  static Color color(String name) {
    switch (name) {
      case "title":
      case "gold":
        return Settings.GOLD_COLOR;
      case "good":
        return Settings.GREEN_TEXT_COLOR;
      case "bad":
        return Settings.RED_TEXT_COLOR;
      case "dim":
        return DIM;
      case "adv":
        return Advisor.color();
      case "win":
        return Advisor.winColor();
      default:
        return Settings.CREAM_COLOR;
    }
  }

  /**
   * The game's {@code render} exits the game on any exception it catches, and BaseMod's hook runs
   * inside it: a failure here turns the overlay off for the rest of the run instead.
   */
  @Override
  public void receiveRender(SpriteBatch sb) {
    if (broken) {
      return;
    }
    before.set(sb.getColor());
    BitmapFont.BitmapFontData head = null;
    BitmapFont.BitmapFontData body = null;
    float headX = 1.0F, headY = 1.0F, bodyX = 1.0F, bodyY = 1.0F;
    try {
      head = FontHelper.tipHeaderFont.getData();
      body = FontHelper.tipBodyFont.getData();
      headX = head.scaleX;
      headY = head.scaleY;
      bodyX = body.scaleX;
      bodyY = body.scaleY;
      render(sb);
    } catch (Throwable e) {
      broken = true;
      System.err.println("selfsts hud: the overlay is off after " + e);
    } finally {
      // The batch's colour and the tips' fonts as the game left them (the tips draw after us).
      sb.setColor(before);
      if (head != null && body != null) {
        head.setScale(headX, headY);
        body.setScale(bodyX, bodyY);
      }
    }
  }

  /**
   * The box's width for lines that need {@code fit}: {@code fit} when wider than the box, else the
   * box's width until the lines have fit a narrower box for {@link #SHRINK_NANOS}, then the widest
   * of those lines (one move, never back out for a line seen in the meantime).
   */
  private static float steadyWidth(Width st, float fit, long now) {
    if (fit >= st.width) {
      st.width = fit;
      st.narrowing = false;
    } else if (!st.narrowing) {
      st.narrowing = true;
      st.narrowSince = now;
      st.narrowTo = fit;
    } else {
      st.narrowTo = Math.max(st.narrowTo, fit);
      if (now - st.narrowSince > SHRINK_NANOS) {
        st.width = st.narrowTo;
        st.narrowing = false;
      }
    }
    return st.width;
  }

  /**
   * The tips' two fonts as {@code FontHelper.initialize} makes them (its {@code prepFont}: the face
   * of each one's own font file, the parameters in force at its call, {@code Settings.BIG_TEXT_MODE}'s
   * 1.2, {@code scaleForPixelHeight}, integer positions, colour markup), at {@link #FONT_SCALE} times
   * the size. The English game's sizes ({@code fontScale} 1). Incremental fonts draw glyphs from
   * their generator, so the generators live as long as the fonts. A failure leaves the tips' fonts,
   * scaled, for the rest of the run.
   */
  private void makeFonts() {
    if (fontsFailed || (headFont != null && fontsAt == Settings.scale)) {
      return;
    }
    try {
      disposeFonts();
      float s = Settings.scale;
      // tipBodyFont (FontHelper.java:214): Kreon-Regular, gamma 0.9, no border, the quarter-black shadow at 3 * scale.
      bodyFont = make(FontHelper.tipBodyFont, 22.0F, 0.9F, 0.9F, 0.0F, new Color(0.4F, 0.1F, 0.1F, 1.0F), false,
          Settings.QUARTER_TRANSPARENT_BLACK_COLOR, (int) (3.0F * s), (int) (3.0F * s), 0);
      // tipHeaderFont (FontHelper.java:348): Kreon-Bold, gamma 2, a straight dark-grey border of 2 * scale, a shadow
      // of 0.33 at 1, and the letter spacing of -1 from a 1600-pixel-wide window up (FontHelper.java:322).
      headFont = make(FontHelper.tipHeaderFont, 23.0F, 2.0F, 2.0F, 2.0F * s, Color.DARK_GRAY, true,
          new Color(0.0F, 0.0F, 0.0F, 0.33F), 1, 1, Settings.WIDTH >= 1600 ? -1 : 0);
      fontsAt = s;
    } catch (Throwable e) {
      fontsFailed = true;
      disposeFonts();
      System.err.println("selfsts hud: the tips' fonts scaled instead of the panel's own: " + e);
    }
  }

  private BitmapFont make(BitmapFont tip, float size, float gamma, float borderGamma, float borderWidth,
      Color borderColor, boolean borderStraight, Color shadow, int shadowX, int shadowY, int spaceX) {
    return make(tip, size, gamma, borderGamma, borderWidth, borderColor, borderStraight, shadow, shadowX, shadowY, spaceX, false);
  }

  /** {@code smooth}: linear filters, for a font that is also drawn scaled (the same pixels at its own size). */
  private BitmapFont make(BitmapFont tip, float size, float gamma, float borderGamma, float borderWidth,
      Color borderColor, boolean borderStraight, Color shadow, int shadowX, int shadowY, int spaceX, boolean smooth) {
    FreeTypeFontGenerator g = new FreeTypeFontGenerator(tip.getData().getFontFile());
    generators.add(g);
    FreeTypeFontGenerator.FreeTypeFontParameter p = new FreeTypeFontGenerator.FreeTypeFontParameter();
    p.characters = "";
    p.incremental = true;
    p.size = Math.round(size * (Settings.BIG_TEXT_MODE ? 1.2F : 1.0F) * FONT_SCALE * Settings.scale);
    p.gamma = gamma;
    p.spaceX = spaceX;
    p.borderColor = borderColor;
    p.borderStraight = borderStraight;
    p.borderWidth = borderWidth;
    p.borderGamma = borderGamma;
    p.shadowColor = shadow;
    p.shadowOffsetX = shadowX;
    p.shadowOffsetY = shadowY;
    p.minFilter = smooth ? Texture.TextureFilter.Linear : Texture.TextureFilter.Nearest;
    p.magFilter = smooth ? Texture.TextureFilter.Linear : Texture.TextureFilter.MipMapLinearNearest;
    g.scaleForPixelHeight(p.size);
    BitmapFont f = g.generateFont(p);
    f.setUseIntegerPositions(true);
    f.getData().markupEnabled = true;
    return f;
  }

  private void disposeFonts() {
    disposeDeckFont();
    for (BitmapFont f : new BitmapFont[] {headFont, bodyFont}) {
      if (f != null) {
        f.dispose();
      }
    }
    headFont = bodyFont = null;
    for (FreeTypeFontGenerator g : generators) {
      g.dispose();
    }
    generators.clear();
    dotOk.clear();
  }

  private void disposeDeckFont() {
    for (BitmapFont f : deckFonts.values()) {
      dotOk.remove(f);
      f.dispose();
    }
    deckFonts.clear();
    for (BitmapFont f : deckHeadFonts.values()) {
      dotOk.remove(f);
      f.dispose();
    }
    deckHeadFonts.clear();
    for (FreeTypeFontGenerator g : deckGenerators) {
      g.dispose();
    }
    deckGenerators.clear();
    deckFitValid = false;
  }

  /**
   * The deck panel's font: the panels' body font rasterized at {@code scale} times its size (a font drawn scaled down
   * reads blurred), kept by pixel size. The body font itself at its own size, without the panels' own fonts (the tips'
   * scaled are the fallback) and after a failure.
   */
  private BitmapFont deckFont(BitmapFont body, float scale) {
    float big = Settings.BIG_TEXT_MODE ? 1.2F : 1.0F;
    int size = Math.round(22.0F * scale * big * FONT_SCALE * Settings.scale);
    if (bodyFont == null || deckFontFailed || size == Math.round(22.0F * big * FONT_SCALE * Settings.scale)) {
      return body;
    }
    BitmapFont f = deckFonts.get(size);
    if (f != null) {
      return f;
    }
    try {
      float s = Settings.scale * scale;
      f = make(FontHelper.tipBodyFont, 22.0F * scale, 0.9F, 0.9F, 0.0F, new Color(0.4F, 0.1F, 0.1F, 1.0F), false,
          Settings.QUARTER_TRANSPARENT_BLACK_COLOR, Math.max(1, (int) (3.0F * s)), Math.max(1, (int) (3.0F * s)), 0, true);
      deckGenerators.add(generators.remove(generators.size() - 1));
      deckFonts.put(size, f);
      return f;
    } catch (Throwable e) {
      deckFontFailed = true;
      System.err.println("selfsts hud: the deck panel in the panels' own font: " + e);
      return body;
    }
  }

  /** The panels' bold face (their titles') at the deck panel's text size (as {@link #deckFont}; the header font itself where that one is the body font). */
  private BitmapFont deckHeadFont(BitmapFont header, float scale) {
    float big = Settings.BIG_TEXT_MODE ? 1.2F : 1.0F;
    int size = Math.round(23.0F * scale * big * FONT_SCALE * Settings.scale);
    if (headFont == null || deckFontFailed || size == Math.round(23.0F * big * FONT_SCALE * Settings.scale)) {
      return header;
    }
    BitmapFont f = deckHeadFonts.get(size);
    if (f != null) {
      return f;
    }
    try {
      f = make(FontHelper.tipHeaderFont, 23.0F * scale, 2.0F, 2.0F, 2.0F * Settings.scale * scale, Color.DARK_GRAY, true,
          new Color(0.0F, 0.0F, 0.0F, 0.33F), 1, 1, Settings.WIDTH >= 1600 ? -1 : 0, true);
      deckGenerators.add(generators.remove(generators.size() - 1));
      deckHeadFonts.put(size, f);
      return f;
    } catch (Throwable e) {
      deckFontFailed = true;
      System.err.println("selfsts hud: the deck panel in the panels' own font: " + e);
      return header;
    }
  }

  private void render(SpriteBatch sb) {
    keysDrawn = 0;
    // (A panel of another run than the one on the screen is none: `latestSeed`.)
    List<Line> lines = ofThisRun(latestSeed) ? latest : null;
    WPanel wp = ofThisRun(latestWSeed) ? latestW : null;
    List<Line> advLines = Advisor.panel();
    if ((lines == null && wp == null && advLines == null) || CardCrawlGame.mode != CardCrawlGame.GameMode.GAMEPLAY
        || AbstractDungeon.player == null || CardCrawlGame.dungeon == null) {
      return;
    }
    long now = System.nanoTime();
    long age = lines == null ? Long.MAX_VALUE : now - receivedAt;
    long wAge = wp == null ? Long.MAX_VALUE : now - receivedWAt;
    if (age > HIDE_NANOS) {
      hudWidth.width = 0.0F;  // the next run's panel starts at its own width
      hudWidth.narrowing = false;
    }
    if (age > HIDE_NANOS && wAge > HIDE_NANOS && advLines == null) {
      return;
    }
    makeFonts();
    BitmapFont header = headFont != null ? headFont : FontHelper.tipHeaderFont;
    BitmapFont text = bodyFont != null ? bodyFont : FontHelper.tipBodyFont;
    if (headFont == null) {
      // The fallback: the tips' own fonts scaled (receiveRender restores their scale).
      FontHelper.tipHeaderFont.getData().setScale(FONT_SCALE);
      FontHelper.tipBodyFont.getData().setScale(FONT_SCALE);
    }
    // The advisor's marks first: the panels draw over them.
    Advisor.render(sb, header, text);
    LogPanel log = Advisor.log();
    logDrawn = 0;
    logBox = null;
    if (log != null) {
      renderLog(sb, log, header, text);
    }
    float s = Settings.scale;
    // Below the top bar and the relic row (their bottom at HEIGHT - 138 * scale), about 15% down. On the left, under
    // the log panel (or at the top where it is not drawn): the win-probability panel, the advisor's below it. On the
    // right: the HUD's text panel, the deck panel's column below it.
    float top = Math.min(Settings.HEIGHT * 0.85F, Settings.HEIGHT - 160.0F * s);
    float leftAnchor = logBox == null ? top : logBox.y - 20.0F * s;
    if (wAge <= HIDE_NANOS) {
      leftAnchor = renderW(sb, wp, wAge > STALE_NANOS, leftAnchor, header, text) - 20.0F * s;
    }
    if (advLines != null && !advLines.isEmpty()) {  // (empty: hidden by its key)
      renderLines(sb, advLines, false, leftAnchor, header, text, advWidth, now, true);
    }
    float anchor = top;
    rightBoxes.clear();
    if (age <= HIDE_NANOS) {
      anchor = renderLines(sb, lines, age > STALE_NANOS, anchor, header, text, hudWidth, now, false) - 20.0F * s;
    }
    // The deck panel last: it takes the room the others leave.
    deckDrawn = 0;
    DeckPanel.Style deck = Advisor.deck();
    if (deck != null && !deckBroken) {
      try {
        renderDeck(sb, deck, header, text, anchor);
      } catch (Throwable e) {
        deckBroken = true;  // (the deck panel alone: the other panels and the marks stay)
        System.err.println("selfsts hud: the deck panel is off after " + e);
        e.printStackTrace();
      }
    }
    // The list of keys over everything else, while its key has it shown; and what a key just did.
    List<String[]> keys = Advisor.keys();
    if (keys != null) {
      renderKeys(sb, keys, header, text);
    }
    String notice = Advisor.notice();
    if (notice != null) {
      renderNotice(sb, notice, Advisor.noticeAlpha(), header);
    }
  }

  /** A key's notice ({@link Advisor#notice}, version 21): one line in a box, in the window's upper middle, fading out. */
  private void renderNotice(SpriteBatch sb, String notice, float alpha, BitmapFont header) {
    float s = Settings.scale;
    float k = s * FONT_SCALE;
    float padX = 26.0F * k;
    String t = drawable(header, notice);
    float w = 2.0F * padX + FontHelper.getWidth(header, t, 1.0F);
    float h = 60.0F * k;
    float x = (Settings.WIDTH - w) / 2.0F;
    float y = Settings.HEIGHT * 0.72F;
    float edge = Math.min(32.0F * s, h / 2.0F);
    sb.setColor(0.0F, 0.0F, 0.0F, 0.5F * alpha);
    drawBox(sb, x + 9.0F * s, y - 14.0F * s, w, h, edge);
    sb.setColor(1.0F, 1.0F, 1.0F, alpha);
    drawBox(sb, x, y, w, h, edge);
    scratch.set(Advisor.color());
    scratch.a = alpha;
    FontHelper.renderFontLeftTopAligned(sb, header, t, x + padX, y + h - 17.0F * k, scratch);
  }

  /** The rows of the list of keys drawn in the last frame (0: not shown; {@code selfsts.keys}, for the agent's log). */
  static volatile int keysDrawn;

  /**
   * The list of keys ({@link Advisor#keys}, version 21) in the middle of the window: a title, then a row per key, its
   * name in the advisor's colour in a column of its own and beside it what the key does as things stand. As wide as
   * its longest row: nothing in it is cut.
   */
  private void renderKeys(SpriteBatch sb, List<String[]> rows, BitmapFont header, BitmapFont text) {
    float s = Settings.scale;
    float k = s * FONT_SCALE;
    float padX = 26.0F * k;
    float gap = 20.0F * k;
    float lineH = 29.0F * k;
    float titleH = 38.0F * k;
    String title = "Keyboard shortcuts";
    float keyW = 0.0F;
    float textW = 0.0F;
    for (String[] r : rows) {
      keyW = Math.max(keyW, FontHelper.getWidth(header, drawable(header, r[0]), 1.0F));
      textW = Math.max(textW, FontHelper.getWidth(text, drawable(text, r[1]), 1.0F));
    }
    float w = 2.0F * padX + Math.max(FontHelper.getWidth(header, title, 1.0F), keyW + gap + textW);
    float h = 18.0F * k + titleH + rows.size() * lineH + 12.0F * k;
    float x = (Settings.WIDTH - w) / 2.0F;
    float y = (Settings.HEIGHT - h) / 2.0F + Settings.HEIGHT * 0.05F;
    float edge = Math.min(32.0F * s, h / 2.0F);
    sb.setColor(0.0F, 0.0F, 0.0F, 0.5F);
    drawBox(sb, x + 9.0F * s, y - 14.0F * s, w, h, edge);
    sb.setColor(1.0F, 1.0F, 1.0F, 1.0F);
    drawBox(sb, x, y, w, h, edge);
    drawBox(sb, x, y, w, h, edge);  // (twice: the tip's box is see-through, and this one stands over the game's cards)
    float ty = y + h - 18.0F * k;
    scratch.set(Settings.GOLD_COLOR);
    FontHelper.renderFontLeftTopAligned(sb, header, title, x + padX, ty, scratch);
    ty -= titleH;
    for (String[] r : rows) {
      scratch.set(Advisor.color());
      FontHelper.renderFontLeftTopAligned(sb, header, drawable(header, r[0]), x + padX, ty, scratch);
      scratch.set(Settings.CREAM_COLOR);
      FontHelper.renderFontLeftTopAligned(sb, text, drawable(text, r[1]), x + padX + keyW + gap, ty, scratch);
      ty -= lineH;
    }
    keysDrawn = rows.size();
  }

  /**
   * A text panel's steady width ({@link #steadyWidth}'s state, one per panel): the box's width as last drawn; since
   * when its lines have fit a narrower box, and the widest of them.
   */
  private static final class Width {
    float width;
    boolean narrowing;
    long narrowSince;
    float narrowTo;
  }

  /** The log panel's lines drawn in the last frame (0: hidden or none; {@code selfsts.marks}, for the agent's log). */
  static volatile int logDrawn;

  private final Width hudWidth = new Width();
  private final Width advWidth = new Width();

  /** The boxes drawn this frame: the right column's panel (the HUD's) and the log panel's. */
  private final List<DeckPanel.Box> rightBoxes = new ArrayList<>();
  private DeckPanel.Box logBox;

  /** The deck panel's cells drawn in the last frame (0: hidden or none; {@code selfsts.marks}, for the agent's log). */
  static volatile int deckDrawn;
  private boolean deckBroken;
  /** The deck panel as last laid out, and what it was laid out for ({@link #renderDeck}). */
  private DeckPanel.Fitted deckFit;
  private boolean deckFitValid;
  private long deckKey;
  /** The room {@link #deckFit} was made in: within a room it is the layout the next one starts from. */
  private long deckRoom = -1;
  /** The tints of a rare and an uncommon card's name, and the style they were read from. */
  private final Color deckRare = new Color();
  private final Color deckUncommon = new Color();
  private int deckTints;
  private final IdentityHashMap<AbstractCard, Boolean> deckSeen = new IdentityHashMap<>();
  private final List<AbstractCard> deckCards = new ArrayList<>();

  /**
   * A text panel (the HUD's at the window's right edge, the advisor's at its left one: {@code left}) with its top at
   * {@code anchor} or below the monsters' intents it would cover: the first line the title (the header font), each
   * line its segments left to right. Returns its bottom.
   */
  private float renderLines(SpriteBatch sb, List<Line> lines, boolean stale, float anchor, BitmapFont header, BitmapFont text,
      Width state, long now, boolean left) {
    float s = Settings.scale;
    float k = s * FONT_SCALE;  // the text's measures
    float padX = 22.0F * k;
    float lineH = 26.0F * k;
    float titleH = 32.0F * k;
    float textW = 0.0F;
    for (int i = 0; i < lines.size(); i++) {
      BitmapFont font = i == 0 ? header : text;
      float w = 0.0F;
      Line l = lines.get(i);
      for (String t : l.texts) {
        w += FontHelper.getWidth(font, drawable(font, t), 1.0F);
      }
      textW = Math.max(textW, w);
    }
    float w = steadyWidth(state, Math.max(280.0F * k, Math.min(560.0F * k, textW + 2.0F * padX)), now);
    float h = 18.0F * k + titleH + (lines.size() - 1) * lineH + 14.0F * k;
    float x = left ? 24.0F * s : Settings.WIDTH - w - 24.0F * s;
    float top = clearOfIntents(x, anchor, w, h, 8.0F * s);
    float y = top - h;
    if (!left) {
      rightBoxes.add(new DeckPanel.Box(x, y, w, h));
    }

    float alpha = stale ? 0.45F : 0.85F;
    float edge = Math.min(32.0F * s, h / 2.0F);
    sb.setColor(0.0F, 0.0F, 0.0F, alpha * 0.5F);
    drawBox(sb, x + 9.0F * s, y - 14.0F * s, w, h, edge);
    sb.setColor(1.0F, 1.0F, 1.0F, alpha);
    drawBox(sb, x, y, w, h, edge);

    float ty = top - 18.0F * k;
    for (int i = 0; i < lines.size(); i++) {
      BitmapFont font = i == 0 ? header : text;
      Line l = lines.get(i);
      float tx = x + padX;
      for (int j = 0; j < l.texts.size(); j++) {
        String t = drawable(font, l.texts.get(j));
        scratch.set(stale ? DIM : color(l.colors.get(j)));
        scratch.a = stale ? 0.7F : 1.0F;
        FontHelper.renderFontLeftTopAligned(sb, font, t, tx, ty, scratch);
        tx += FontHelper.getWidth(font, t, 1.0F);
      }
      ty -= i == 0 ? titleH : lineH;
    }
    return y;
  }

  /**
   * The log panel ({@link LogPanel}, version 14) at the top left, below the relic row (or at the payload's {@code y}):
   * a title line, then the last rooms' lines in three columns (the floor, the room, what happened) and, where the
   * agent tells it, a fourth at the right (the win probability at the floor's end and its change: version 17), the
   * newest floor's at full strength and the older ones dimmer. Not drawn over a full screen (the map, a reward, the shop,
   * a card grid: it would cover what is being chosen) unless the payload says so. In a fight that surrounds the
   * player it stands over the monster on the left (version 16; until then it was not drawn there: the user, 2026-11-19,
   * "it's actually fine to show the whole thing. After all, it could be toggled easily with `L`").
   */
  private void renderLog(SpriteBatch sb, LogPanel lp, BitmapFont header, BitmapFont text) {
    if (AbstractDungeon.isScreenUp && !lp.onScreens) {
      return;
    }
    float s = Settings.scale;
    float k = s * FONT_SCALE;
    float padX = 20.0F * k;
    float gap = 12.0F * k;
    float lineH = 25.0F * k;
    float titleH = lp.title == null ? 0.0F : 31.0F * k;
    final BitmapFont font = text;
    lp.layout(t -> FontHelper.getWidth(font, drawable(font, t), 1.0F), Math.min(lp.width * k, Settings.WIDTH * 0.48F), padX, gap, k);
    if (lp.drawn.isEmpty()) {
      return;
    }
    // (The title names no key since version 21: Advisor.keys.)
    float titleW = lp.title == null ? 0.0F : FontHelper.getWidth(header, drawable(header, lp.title), 1.0F);
    float winCol = lp.winW > 0.0F ? gap + lp.winW + lp.winGap + lp.changeW : 0.0F;
    float w = 2.0F * padX + Math.max(titleW, lp.floorW + gap + lp.roomW + gap + lp.textW + winCol);
    float h = 16.0F * k + titleH + lp.drawn.size() * lineH + 12.0F * k;
    float x = 24.0F * s;
    float top = lp.y >= 0.0F ? Settings.HEIGHT * Math.min(1.0F, lp.y)
        : Math.min(Settings.HEIGHT * 0.85F, Settings.HEIGHT - 160.0F * s);
    float y = top - h;
    logBox = new DeckPanel.Box(x, y, w, h);
    float edge = Math.min(32.0F * s, h / 2.0F);
    sb.setColor(0.0F, 0.0F, 0.0F, 0.85F * 0.5F);
    drawBox(sb, x + 9.0F * s, y - 14.0F * s, w, h, edge);
    sb.setColor(1.0F, 1.0F, 1.0F, 0.85F);
    drawBox(sb, x, y, w, h, edge);
    float ty = top - 16.0F * k;
    if (lp.title != null) {
      scratch.set(Settings.GOLD_COLOR);
      String title = drawable(header, lp.title);
      FontHelper.renderFontLeftTopAligned(sb, header, title, x + padX, ty, scratch);
      ty -= titleH;
    }
    logDrawn = lp.drawn.size();
    float roomX = x + padX + lp.floorW + gap;
    float textX = roomX + lp.roomW + gap;
    for (LogPanel.Drawn d : lp.drawn) {
      float a = d.fresh ? 1.0F : 0.62F;
      if (d.floor != null) {
        scratch.set(Settings.CREAM_COLOR);  // (gold is what was chosen: the floor and the room are plain for every room)
        scratch.a = a;
        FontHelper.renderFontRightTopAligned(sb, text, d.floor, x + padX + lp.floorW, ty, scratch);
      }
      if (d.room != null) {
        scratch.set(color(d.roomColor));
        scratch.a = a;
        FontHelper.renderFontLeftTopAligned(sb, text, drawable(text, d.room), roomX, ty, scratch);
      }
      float tx = textX;
      for (int j = 0; j < d.texts.size(); j++) {
        String t = drawable(text, d.texts.get(j));
        scratch.set(color(d.colors.get(j)));
        scratch.a = a;
        FontHelper.renderFontLeftTopAligned(sb, text, t, tx, ty, scratch);
        tx += FontHelper.getWidth(text, t, 1.0F);
      }
      if (d.win != null) {
        // The win probability at the floor's end, and its change in the gain's or the loss's colour: a column at the
        // panel's right, the values' right edges in line.
        float right = x + w - padX;
        scratch.set(Settings.CREAM_COLOR);
        scratch.a = a;
        FontHelper.renderFontRightTopAligned(sb, text, d.win, right - lp.changeW - lp.winGap, ty, scratch);
        if (d.change != null) {
          scratch.set(color(d.changeColor));
          scratch.a = a;
          FontHelper.renderFontRightTopAligned(sb, text, d.change, right, ty, scratch);
        }
      }
      ty -= lineH;
    }
  }

  /**
   * The deck panel ({@link DeckPanel}, version 15): the player's cards by name in columns. In a fight the cards in
   * play (the hand, the draw and discard piles, and a card being played: not what was exhausted), elsewhere the run's
   * deck.
   *
   * <p>Where: the right column from below the relic row, two names a row and filled down each column: in every room
   * with no screen up (a fight too: the user's choice, over the monsters that stand there, whose intents are drawn
   * again over it while the human plays, {@link #redrawIntents}) and over a reward screen (the rewards, a card reward, the boss relics),
   * right of the cards offered. But in an event with a picture, whose text and options stand on the right: there the
   * band below the relic row from the log panel to the window's right edge, filled across, above the event's text.
   * Not over any other screen (the map, the shop's wares, a card grid, a pile's view).
   */
  private void renderDeck(SpriteBatch sb, DeckPanel.Style st, BitmapFont header, BitmapFont body, float anchor) {
    AbstractPlayer p = AbstractDungeon.player;
    AbstractRoom room = AbstractDungeon.getCurrMapNode() == null ? null : AbstractDungeon.getCurrRoom();
    if (p == null || room == null) {
      return;
    }
    boolean combat = room.phase == AbstractRoom.RoomPhase.COMBAT;
    // The column, but for an event with a picture: its text and its options stand where the column would.
    boolean side;
    if (!AbstractDungeon.isScreenUp) {
      side = combat || !(room.event instanceof AbstractImageEvent);
    } else if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.CARD_REWARD
        || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.COMBAT_REWARD
        || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.BOSS_REWARD) {
      side = true;
    } else {
      return;
    }
    deckCards.clear();
    if (combat) {
      deckSeen.clear();
      for (CardGroup g : new CardGroup[] {p.hand, p.drawPile, p.discardPile}) {
        for (AbstractCard c : g.group) {
          if (deckSeen.put(c, Boolean.TRUE) == null) {
            deckCards.add(c);
          }
        }
      }
      // A card on its way through a play (not the copy another card plays: that one is gone after it).
      for (AbstractCard c : p.limbo.group) {
        if (!c.purgeOnUse && deckSeen.put(c, Boolean.TRUE) == null) {
          deckCards.add(c);
        }
      }
      AbstractCard used = p.cardInUse;
      if (used != null && !used.purgeOnUse && deckSeen.put(used, Boolean.TRUE) == null) {
        deckCards.add(used);
      }
      deckSeen.clear();
    } else {
      deckCards.addAll(p.masterDeck.group);
    }

    float s = Settings.scale;
    float k = s * FONT_SCALE;
    float top;
    float floor;
    float left;
    float right = Settings.WIDTH - 24.0F * s;
    List<DeckPanel.Box> obstacles = new ArrayList<>();
    List<DeckPanel.Box> holes = new ArrayList<>();
    if (side) {
      // The right column, two names a row: no wider than two long names need (DeckPanel.columnWidth), so it stands
      // over as little of a fight as it can; right of a card reward's cards.
      top = anchor;
      floor = Settings.HEIGHT * 0.08F;
      BitmapFont bold = deckFont(body, st.scale) == body ? header : deckHeadFont(header, st.scale);
      float kk = deckFont(body, st.scale) == body ? k : k * st.scale;
      left = right - DeckPanel.columnWidth(FontHelper.getWidth(bold, DeckPanel.REF, 1.0F), DeckPanel.metrics(s, k, kk));
      if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.CARD_REWARD && AbstractDungeon.isScreenUp
          && AbstractDungeon.cardRewardScreen.rewardGroup != null) {
        for (AbstractCard c : AbstractDungeon.cardRewardScreen.rewardGroup) {
          left = Math.max(left, c.target_x + AbstractCard.IMG_WIDTH / 2.0F + 16.0F * s);  // (a hovered card's full size)
        }
      }
      if (combat && !AbstractDungeon.isScreenUp && room.monsters != null) {
        // In a fight the column stands over the monsters on the right (the user's choice), down to above the End
        // Turn button. While the human plays (or always, or never: the style) its cells leave each intent free, and
        // the intent is drawn again over the panel (redrawIntents).
        floor = Settings.HEIGHT * 0.30F;
        boolean free = st.intents == 2 || (st.intents == 1 && !Advisor.autoplay);
        for (AbstractMonster m : free ? room.monsters.monsters : new ArrayList<AbstractMonster>()) {
          // (A half-dead monster comes back where it stood: the Darklings, the Awakened One.)
          if (m == null || m.isDying || m.isDead || m.escaped || m.isEscaping || m.intentHb == null) {
            continue;
          }
          // The intent as drawn (J:monsters/AbstractMonster.java:831-841, 921-990): its 128-pixel image's art reaches
          // 38 from the centre (the largest attack's), it bobs a few pixels, and the damage is written from 30 left
          // of the centre. Where it stands, not where an attack's lunge has it this frame.
          holes.add(new DeckPanel.Box(m.intentHb.cX - m.animX - 46.0F * s, m.intentHb.cY - 46.0F * s, 118.0F * s, 90.0F * s));
        }
      }
    } else {
      // The band of an event with a picture: from the log panel to the window's right edge (to the HUD's panel where
      // it is on), above the event's text (J:events/GenericEventDialog.java:46: EVENT_Y + 300 * scale); the event's
      // title (:32-33, centred at 570 * xScale) is under the log panel and this one.
      top = Math.min(Settings.HEIGHT * 0.85F, Settings.HEIGHT - 160.0F * s);
      left = logBox == null ? 24.0F * s : logBox.x + logBox.w + 16.0F * s;
      for (DeckPanel.Box b : rightBoxes) {
        right = Math.min(right, b.x - 16.0F * s);
      }
      floor = Math.max(Settings.HEIGHT * 0.65F, Settings.EVENT_Y + 312.0F * s);
    }

    // A room's layout is kept while it shows every card (DeckPanel.fit's `last`): the text only shrinks within a
    // room, and a part of the band once taken is not left, so a status card added and exhausted moves nothing.
    long roomKey = (AbstractDungeon.floorNum * 4L + (side ? 2 : 0) + (combat ? 1 : 0)) * 31 + st.hashCode();
    if (roomKey != deckRoom) {
      deckRoom = roomKey;
      deckFit = null;
      deckFitValid = false;
    }
    // Laid out again only when the cards, the style or the place change.
    long key = roomKey;
    key = key * 31 + Float.floatToIntBits(left);
    key = key * 31 + Float.floatToIntBits(right);
    key = key * 31 + Float.floatToIntBits(top);
    key = key * 31 + Float.floatToIntBits(floor);
    key = key * 31 + Float.floatToIntBits(s);
    for (DeckPanel.Box o : holes) {
      key = key * 31 + Math.round(o.x);
      key = key * 31 + Math.round(o.y);
    }
    for (AbstractCard c : deckCards) {
      key = key * 31 + (c.name == null ? 0 : c.name.hashCode());
    }
    if (!deckFitValid || key != deckKey) {
      DeckPanel.Tally tally = new DeckPanel.Tally();
      for (AbstractCard c : deckCards) {
        int rarity = c.rarity == AbstractCard.CardRarity.RARE ? 0 : c.rarity == AbstractCard.CardRarity.UNCOMMON ? 1
            : c.rarity == AbstractCard.CardRarity.COMMON ? 2 : 3;
        tally.add(c.name, c.type == null ? 0 : c.type.ordinal(), c.timesUpgraded, rarity);
      }
      final BitmapFont[] taken = new BitmapFont[] {body, header};
      final BitmapFont panels = body;
      final BitmapFont titles = header;
      DeckPanel.Fonts fonts = new DeckPanel.Fonts() {
        @Override
        public float use(float scale) {
          taken[0] = deckFont(panels, scale);
          taken[1] = taken[0] == panels ? titles : deckHeadFont(titles, scale);
          return taken[0] == panels ? 1.0F : scale;
        }

        @Override
        public float width(String t) {
          return FontHelper.getWidth(taken[0], t, 1.0F);
        }

        @Override
        public float boldWidth(String t) {
          return FontHelper.getWidth(taken[1], t, 1.0F);
        }
      };
      deckFit = DeckPanel.fit(tally.entries(st), tally.cards, st, fonts, s, k, left, right, top, floor, obstacles, side ? 2 : 0, side, holes, deckFit);
      deckKey = key;
      deckFitValid = true;
    }
    if (deckFit == null) {
      return;  // (no room: nothing drawn until something changes)
    }
    if (deckTints != st.hashCode()) {
      deckRare.set(Color.valueOf(st.rare));
      deckUncommon.set(Color.valueOf(st.uncommon));
      deckTints = st.hashCode();
    }
    DeckPanel.Layout l = deckFit.layout;
    DeckPanel.Metrics mt = deckFit.metrics;
    BitmapFont f = deckFont(body, deckFit.asked);
    BitmapFont hf = f == body ? header : deckHeadFont(header, deckFit.asked);
    float edge = Math.min(32.0F * s, l.h / 2.0F);
    sb.setColor(0.0F, 0.0F, 0.0F, 0.85F * 0.5F);
    drawBox(sb, l.x + 9.0F * s, l.y - 14.0F * s, l.w, l.h, edge);
    sb.setColor(1.0F, 1.0F, 1.0F, 0.85F);
    drawBox(sb, l.x, l.y, l.w, l.h, edge);
    float ty = l.y + l.h - mt.padTop;
    BitmapFont.BitmapFontData data = f.getData();
    float fx = data.scaleX;
    float fy = data.scaleY;
    BitmapFont.BitmapFontData boldData = hf.getData();
    float bx = boldData.scaleX;
    float by = boldData.scaleY;
    try {
      for (DeckPanel.Cell c : l.cells) {
        float x = l.colX[c.col];
        float y = ty - c.row * mt.lineH;
        float q = c.squeeze;
        if (q < 1.0F) {
          // A name wider than its cell, drawn narrower: both faces (an upgraded card's name is in the bold one).
          data.setScale(fx * q, fy);
          boldData.setScale(bx * q, by);
        }
        scratch.set(c.color.equals("rare") ? deckRare : c.color.equals("uncommon") ? deckUncommon : color(c.color));
        if (c.bold) {
          // The title and an upgraded card's name in the bold face, on the other names' baseline.
          FontHelper.renderFontLeftTopAligned(sb, hf, c.text, x, y + hf.getCapHeight() - f.getCapHeight(), scratch);
        } else {
          FontHelper.renderFontLeftTopAligned(sb, f, c.text, x, y, scratch);
        }
        if (c.plus != null) {
          scratch.set(Settings.GREEN_TEXT_COLOR);
          FontHelper.renderFontLeftTopAligned(sb, f, c.plus, x + c.textW * q, y, scratch);
        }
        if (c.tail != null) {
          scratch.set(DIM);
          FontHelper.renderFontLeftTopAligned(sb, f, c.tail, x + c.plusW * q, y, scratch);
        }
        if (q < 1.0F) {
          data.setScale(fx, fy);
          boldData.setScale(bx, by);
        }
      }
    } finally {
      data.setScale(fx, fy);
      boldData.setScale(bx, by);
    }
    deckDrawn = l.cells.size();
    if (!holes.isEmpty()) {
      redrawIntents(sb, room, holes, l);
    }
  }

  /** {@code AbstractMonster}'s four private methods that draw an intent, in the order {@code render} calls them (build.sh's AnchorCheck finds them in the jar). */
  static final String[] INTENT_METHODS = {"renderIntentVfxBehind", "renderIntent", "renderIntentVfxAfter", "renderDamageRange"};
  private java.lang.reflect.Method[] intentMethods;
  /** {@code AbstractMonster.intentAngle} ({@link #INTENT_ANGLE}): the one field of the game's those methods write. */
  static final String INTENT_ANGLE = "intentAngle";
  private java.lang.reflect.Field intentAngle;
  private boolean intentFailed;

  /** {@link #INTENT_METHODS} (the check). */
  public static String[] intentMethods() {
    return INTENT_METHODS.clone();
  }

  /** {@link #INTENT_ANGLE} (the check). */
  public static String intentAngleField() {
    return INTENT_ANGLE;
  }

  /**
   * The intents under the deck panel's column, drawn again over it: the monster's own drawing (J:monsters/
   * AbstractMonster.java:782-793, under the same conditions), so what an enemy is about to do is never hidden. The
   * panel's cells leave those places empty ({@code holes}, one a live monster in the room's order). Nothing of the
   * game's is left changed: of the four methods {@code renderIntent} alone writes, the intent colour's alpha (the
   * value the game's own call set this frame) and, for a debuff's intent, the angle its image has turned to
   * (J:monsters/AbstractMonster.java:959-964: a step every call), which is read before the calls and put back after
   * them, so the image turns at the game's speed. After a failure the panel covers the intents for the rest of the
   * run (said once).
   */
  private void redrawIntents(SpriteBatch sb, AbstractRoom room, List<DeckPanel.Box> holes, DeckPanel.Layout l) {
    if (intentFailed || AbstractDungeon.player.isDead || AbstractDungeon.player.hasRelic("Runic Dome")
        || Settings.hideCombatElements) {
      return;
    }
    try {
      if (intentMethods == null) {
        java.lang.reflect.Method[] found = new java.lang.reflect.Method[INTENT_METHODS.length];
        for (int i = 0; i < found.length; i++) {
          found[i] = AbstractMonster.class.getDeclaredMethod(INTENT_METHODS[i], SpriteBatch.class);
          found[i].setAccessible(true);
        }
        java.lang.reflect.Field angle = AbstractMonster.class.getDeclaredField(INTENT_ANGLE);
        angle.setAccessible(true);
        intentAngle = angle;
        intentMethods = found;
      }
      int hole = 0;
      for (AbstractMonster m : room.monsters.monsters) {
        if (m == null || m.isDying || m.isDead || m.escaped || m.isEscaping || m.intentHb == null) {
          continue;  // (as the holes were made)
        }
        DeckPanel.Box o = holes.get(hole++);
        boolean under = o.x < l.x + l.w && o.x + o.w > l.x && o.y < l.y + l.h && o.y + o.h > l.y;
        if (under && m.intent != AbstractMonster.Intent.NONE) {
          float turned = intentAngle.getFloat(m);
          try {
            for (java.lang.reflect.Method draw : intentMethods) {
              draw.invoke(m, sb);
            }
          } finally {
            intentAngle.setFloat(m, turned);
          }
        }
      }
    } catch (Throwable e) {
      intentFailed = true;
      System.err.println("selfsts hud: the intents under the deck panel are not drawn over it: " + e);
    }
  }

  /**
   * The win-probability panel's box: its opacity ({@code -Dselfsts.win.opacity}, 0.1 to 1; the release's 0.85, and the
   * default), and how much of the whole panel is left while the pointer is over it (it eases there: {@link #wFade}).
   * The panel takes no clicks: what is under it is the game's to click. (A local addition to the released mod.)
   */
  public static final String W_OPACITY_PROPERTY = "selfsts.win.opacity";
  static final float W_OPACITY = wOpacity(System.getProperty(W_OPACITY_PROPERTY));
  static final float W_UNDER_POINTER = 0.25F;
  private float wFade = 1.0F;

  /** {@code -Dselfsts.win.opacity}'s value: a number from 0.1 to 1, else the release's 0.85. */
  public static float wOpacity(String given) {
    try {
      float v = given == null ? 0.85F : Float.parseFloat(given.trim());
      return v >= 0.1F && v <= 1.0F ? v : 0.85F;
    } catch (NumberFormatException e) {
      return 0.85F;
    }
  }

  private static void drawBox(SpriteBatch sb, float x, float y, float w, float h, float edge) {
    sb.draw(ImageMaster.KEYWORD_TOP, x, y + h - edge, w, edge);
    sb.draw(ImageMaster.KEYWORD_BODY, x, y + edge, w, Math.max(0.0F, h - 2.0F * edge));
    sb.draw(ImageMaster.KEYWORD_BOT, x, y, w, edge);
  }

  /**
   * The win-probability panel ({@link WPanel}, version 10) at the window's left edge, its top at {@code anchor} or
   * below the monsters' intents it would cover; one row: the value ({@code label} in cream, the value in gold, the
   * header font), the sparkline (cream, the latest point a gold dot), the act boundaries (faint grey), the y-range's
   * labels (dim, the body font). Greyed like the HUD's when {@code stale}. Returns the panel's bottom.
   */
  private float renderW(SpriteBatch sb, WPanel wp, boolean stale, float anchor, BitmapFont header, BitmapFont text) {
    float s = Settings.scale;
    float k = s * FONT_SCALE;
    float w = WPanel.width() * k;
    float h = WPanel.height() * k;
    float right = 24.0F * s + w;
    float top = clearOfIntents(right - w, anchor, w, h, 8.0F * s);
    WPanel.Layout l = wp.layout(right, top, k);
    // The box at its opacity; the whole panel fades while the pointer is over it, to show what is under it.
    boolean over = InputHelper.mX >= l.x && InputHelper.mX <= l.x + l.w && InputHelper.mY >= l.y
        && InputHelper.mY <= l.y + l.h;
    wFade += ((over ? W_UNDER_POINTER : 1.0F) - wFade) * Math.min(1.0F, Gdx.graphics.getDeltaTime() * 14.0F);
    float alpha = (stale ? 0.53F : 1.0F) * W_OPACITY * wFade;
    float edge = Math.min(32.0F * s, l.h / 2.0F);
    sb.setColor(0.0F, 0.0F, 0.0F, alpha * 0.5F);
    drawBox(sb, l.x + 9.0F * s, l.y - 14.0F * s, l.w, l.h, edge);
    sb.setColor(1.0F, 1.0F, 1.0F, alpha);
    drawBox(sb, l.x, l.y, l.w, l.h, edge);

    float a = (stale ? 0.7F : 1.0F) * wFade;
    scratch.set(stale ? DIM : Settings.CREAM_COLOR);
    scratch.a = a;
    String lab = wp.label + " ";
    float rowTop = l.midY + 0.5F * header.getCapHeight();  // the value centred on the row's middle
    FontHelper.renderFontLeftTopAligned(sb, header, lab, l.textX, rowTop, scratch);
    scratch.set(stale ? DIM : Settings.GOLD_COLOR);
    scratch.a = a;
    FontHelper.renderFontLeftTopAligned(sb, header, wp.text, l.textX + FontHelper.getWidth(header, lab, 1.0F), rowTop, scratch);
    // The range's labels, right-aligned at the label column's right edge, centred on the chart's top and bottom.
    scratch.set(DIM);
    scratch.a = a;
    float lh = text.getCapHeight();
    FontHelper.renderFontRightTopAligned(sb, text, wp.hiText, l.labelX, l.cy1 + 0.5F * lh, scratch);
    FontHelper.renderFontRightTopAligned(sb, text, wp.loText, l.labelX, l.cy0 + 0.5F * lh, scratch);

    Texture px = ImageMaster.WHITE_SQUARE_IMG;
    float thick = Math.max(1.0F, 2.5F * s);
    sb.setColor(0.62F, 0.62F, 0.62F, 0.45F * a);
    for (float mx : l.marks) {
      sb.draw(px, mx - 0.5F * thick * 0.6F, l.cy0 - 4.0F * s, thick * 0.6F, l.cy1 - l.cy0 + 8.0F * s);
    }
    Color line = stale ? DIM : Settings.CREAM_COLOR;
    sb.setColor(line.r, line.g, line.b, a);
    for (int i = 1; i < l.px.length; i++) {
      segment(sb, px, l.px[i - 1], l.py[i - 1], l.px[i], l.py[i], thick);
    }
    int last = l.px.length - 1;
    Color dot = stale ? DIM : Settings.GOLD_COLOR;
    sb.setColor(dot.r, dot.g, dot.b, a);
    float d = 3.0F * thick;
    sb.draw(px, l.px[last] - 0.5F * d, l.py[last] - 0.5F * d, d, d);
    return l.y;
  }

  /** A line of {@code thick} pixels from (x1, y1) to (x2, y2): the white square stretched and turned, a joint square at the start. */
  private static void segment(SpriteBatch sb, Texture px, float x1, float y1, float x2, float y2, float thick) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float len = (float) Math.sqrt(dx * dx + dy * dy);
    float deg = (float) Math.toDegrees(Math.atan2(dy, dx));
    sb.draw(px, x1, y1 - 0.5F * thick, 0.0F, 0.5F * thick, len, thick, 1.0F, 1.0F, deg, 0, 0, px.getWidth(), px.getHeight(),
        false, false);
    sb.draw(px, x1 - 0.5F * thick, y1 - 0.5F * thick, thick, thick);
  }

  /**
   * The panel's top, moved down below any live monster's intent it would cover (a large boss's
   * intents can sit high on the right). Reads the monsters' intent hitboxes only.
   */
  static float clearOfIntents(float x, float top, float w, float h, float margin) {
    AbstractRoom room = AbstractDungeon.getCurrMapNode() == null ? null : AbstractDungeon.getCurrRoom();
    if (room == null || room.phase != AbstractRoom.RoomPhase.COMBAT || room.monsters == null) {
      return top;
    }
    float t = top;
    for (int pass = 0; pass < 4; pass++) {
      float before = t;
      for (AbstractMonster m : room.monsters.monsters) {
        if (m == null || m.isDeadOrEscaped() || m.intentHb == null) {
          continue;
        }
        Hitbox ib = m.intentHb;
        boolean overlapX = ib.x < x + w && x < ib.x + ib.width;
        boolean overlapY = ib.y < t && t - h < ib.y + ib.height;
        if (overlapX && overlapY) {
          t = Math.min(t, ib.y - margin);
        }
      }
      if (t == before) {
        break;
      }
    }
    return Math.max(t, h + 40.0F * Settings.scale);
  }
}
