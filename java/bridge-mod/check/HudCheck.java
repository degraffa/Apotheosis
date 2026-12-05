import com.google.gson.JsonParser;
import java.awt.AlphaComposite;
import java.awt.BasicStroke;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Line2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.InputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.nio.charset.StandardCharsets;
import javax.imageio.ImageIO;
import java.util.ArrayList;
import java.util.List;
import selfsts.bridge.Advisor;
import selfsts.bridge.HudOverlay;
import selfsts.bridge.WPanel;

/**
 * The HUD overlay's channel without the game (build.sh's check, and python/sts_bridge/tests/
 * test_hud.py's round trip): {@code HudOverlay.listen} on 127.0.0.1 keeps the latest well-formed
 * payload of each kind (the HUD's {@code lines}, the win-probability panel's {@code w}) and drops
 * malformed datagrams.
 *
 * <p>{@code java HudCheck}: the self-test (three malformed datagrams, then a payload of each kind; exit 1 unless both
 * are kept and the three are counted). {@code java HudCheck PORT SECONDS}: listens on PORT, prints {@code listening},
 * then the first payload it keeps as {@code HudOverlay.latestText} (exit 1 after SECONDS without one). {@code java
 * HudCheck PORT SECONDS w}: the same for the first {@code w} payload ({@code HudOverlay.latestWText}), {@code java
 * HudCheck PORT SECONDS adv} for the first advisor payload ({@code Advisor.latestText}), {@code java HudCheck PORT SECONDS
 * log} for the first one that carries a log ({@code Advisor.latestLogText}). {@code java
 * HudCheck render OUT.png [WIDTH HEIGHT [JSON]]}: the win-probability panel of a made-up series (or the payload
 * {@code JSON}) drawn into a WIDTH x HEIGHT frame (default 1280 x 720, the pinned profile's window) where the overlay
 * puts it, from the same layout ({@code WPanel.layout}) with the game's own tip textures and fonts out of its jar
 * (on the class path) through java.awt: what the overlay draws, without the game's renderer (its font rasterizer
 * and blending differ in detail). {@code java HudCheck deck OUT.png [key=value ...]}: the deck panel drawn the same
 * way ({@code DeckCheck}: its layout over a made-up deck, or a screenshot as the background).
 */
public class HudCheck {
  static final String MADE_UP = "{\"v\":1,\"seq\":3,\"w\":{\"p\":[0.80,0.83,0.82,0.86,0.85,0.88,0.87,0.84,0.86,0.90,0.89,0.91,0.88,"
      + "0.90,0.92,0.93,0.91,0.94,0.92,0.90,0.89,0.93,0.94,0.95,0.93,0.96,0.95,0.94,0.96,0.97,0.96,0.95,0.97,0.96,0.98,0.97,"
      + "0.912],\"act\":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3],"
      + "\"lo\":0.8,\"hi\":0.98,\"lo_text\":\"80%\",\"hi_text\":\"98%\",\"text\":\"91.2%\",\"label\":\"Win\"}}";

  static void send(int port, String s) throws Exception {
    try (DatagramSocket d = new DatagramSocket()) {
      byte[] b = s.getBytes(StandardCharsets.UTF_8);
      d.send(new DatagramPacket(b, b.length, InetAddress.getLoopbackAddress(), port));
    }
  }

  static String await(double seconds, String kind) throws Exception {
    long end = System.nanoTime() + (long) (seconds * 1e9);
    while (System.nanoTime() < end) {
      String t = kind.equals("w") ? HudOverlay.latestWText() : kind.equals("adv") ? Advisor.latestText()
          : kind.equals("log") ? Advisor.latestLogText() : HudOverlay.latestText();
      if (t != null) {
        return t;
      }
      Thread.sleep(20);
    }
    return null;
  }

  public static void main(String[] a) throws Exception {
    if (a.length > 0 && a[0].equals("render")) {
      render(a);
      return;
    }
    if (a.length > 0 && a[0].equals("deck")) {
      DeckCheck.render(a);
      return;
    }
    boolean self = a.length == 0;
    int port;
    if (self) {
      try (DatagramSocket probe = new DatagramSocket(0, InetAddress.getLoopbackAddress())) {
        port = probe.getLocalPort();
      }
    } else {
      port = Integer.parseInt(a[0]);
    }
    final int p = port;
    Thread t = new Thread(() -> HudOverlay.listen(p), "hud-check");
    t.setDaemon(true);
    t.start();
    Thread.sleep(200);
    if (!self) {
      System.out.println("listening");
      System.out.flush();
      String got = await(Double.parseDouble(a[1]), a.length > 2 ? a[2] : "lines");
      if (got == null) {
        System.exit(1);
      }
      System.out.print(got.endsWith("\n") ? got : got + "\n");
      System.exit(0);
    }
    send(port, "not json");
    send(port, "{\"v\": 1, \"lines\": 3}");
    send(port, "{\"v\":1,\"w\":{\"p\":[0.5,0.6],\"act\":[1],\"lo\":0.4,\"hi\":0.7,\"lo_text\":\"40%\",\"hi_text\":\"70%\","
        + "\"text\":\"60.0%\",\"label\":\"Win\"}}");  // the acts' list too short: malformed
    send(port, "{\"v\":1,\"seq\":1,\"lines\":[[[\"self-sts\",\"title\"]],[[\"Fight win \",\"text\"],[\"87%\",\"good\"]]]}");
    send(port, "{\"v\":1,\"seq\":2,\"w\":{\"p\":[0.5,0.625],\"act\":[1,2],\"lo\":0.4,\"hi\":0.7,\"lo_text\":\"40%\","
        + "\"hi_text\":\"70%\",\"text\":\"62.5%\",\"label\":\"Win\"}}");
    send(port, "{\"adv\":{\"auto\":false,\"marks\":[{\"cmd\":\"end\"}]}}");  // no seq: malformed
    send(port, "{\"adv\":{\"seq\":7,\"auto\":false,\"screen\":\"NONE\",\"floor\":3,\"hand\":[\"a\",\"b\"],\"marks\":["
        + "{\"cmd\":\"play 2 0\",\"p\":0.75,\"uuid\":\"b\",\"win\":\"91.3%\"},{\"cmd\":\"end\",\"p\":0.25,\"win\":[1]}],"
        + "\"lines\":[[[\"Bash\",\"adv\"],[\" win 91.3%\",\"win\"]]],"
        + "\"style\":{\"color\":\"5cff7a\",\"labels\":false,\"win\":\"3399ff\"},\"lost\":true,\"log\":{\"rows\":[{\"f\":\"7\",\"room\":["
        + "\"Campfire\",\"good\"],\"lines\":[[[\"Smith\",\"gold\"],[\". Upgraded: Bash -> Bash+\",\"text\"]]],\"new\":true,\"w\":[\"94.8%\",\"+9.8\",\"good\"]}],"
        + "\"max_lines\":5},\"deck\":{\"scale\":0.8,\"sort\":\"type\",\"title\":\"Cards\",\"rows\":5}}}");
    String got = await(3.0, "lines");
    String gotW = await(3.0, "w");
    String gotA = await(3.0, "adv");
    // A row's win that is not text costs that row its win, not the panel its rows.
    boolean badWin = "Last rooms max=9\n3 Shop | x".equals(java.util.Optional.ofNullable(selfsts.bridge.Advisor.logText(
        "{\"rows\":[{\"f\":\"3\",\"room\":[\"Shop\",\"text\"],\"lines\":[[[\"x\",\"text\"]]],\"w\":[[1,2]]}]}")).orElse(""));
    String deck = DeckCheck.check();
    boolean ok = got != null && got.equals("self-sts|title\nFight win |text;87%|good\n")
        && deck == null && badWin
        && "Win 62.5% [40%, 70%] 1:0.5,2:0.625".equals(gotW)
        && ("7 advise NONE floor=3 hand=2 | play 2 0 0.75 b win=91.3%; end 0.25; | lines=1 color=5cff7aff labels=false"
            + " win=3399ffff lost log=1"
            + " deck[scale=0.8..0.76 sort=type upgraded=bold title=Cards rows=5 rare=f1d27c uncommon=9fd4ee intents=playing]").equals(gotA)
        && "Last rooms max=5\n7 Campfire* [94.8% +9.8] | Smith. Upgraded: Bash -> Bash+".equals(Advisor.latestLogText())
        && HudOverlay.malformedCount() == 4;
    System.out.println("hud overlay: " + (ok ? "the listener keeps the HUD's, the win-probability and the advisor's payloads, drops 4 malformed; the deck panel's layout holds"
        : "FAILED: " + got + " / " + gotW + " / " + gotA + " malformed " + HudOverlay.malformedCount()
            + (deck == null ? "" : " / the deck panel's layout: " + deck)));
    System.exit(ok ? 0 : 1);
  }

  // ---- render: the W panel drawn through java.awt from WPanel's layout --------------------------------------------
  static BufferedImage image(String path) throws Exception {
    try (InputStream in = HudCheck.class.getClassLoader().getResourceAsStream(path)) {
      if (in == null) {
        throw new IllegalStateException("no " + path + " on the class path (the game's jar)");
      }
      return ImageIO.read(in);
    }
  }

  static Font font(String path, float size) throws Exception {
    try (InputStream in = HudCheck.class.getClassLoader().getResourceAsStream(path)) {
      return Font.createFont(Font.TRUETYPE_FONT, in).deriveFont(size);
    }
  }

  /** {@code img} with its colour replaced by {@code rgb}, its alpha times {@code alpha} (SpriteBatch's tint). */
  static BufferedImage tint(BufferedImage img, float r, float g, float b, float alpha) {
    BufferedImage out = new BufferedImage(img.getWidth(), img.getHeight(), BufferedImage.TYPE_INT_ARGB);
    for (int y = 0; y < img.getHeight(); y++) {
      for (int x = 0; x < img.getWidth(); x++) {
        int c = img.getRGB(x, y);
        int a = Math.round(((c >>> 24) & 0xff) * alpha);
        int cr = Math.round(((c >> 16) & 0xff) * r);
        int cg = Math.round(((c >> 8) & 0xff) * g);
        int cb = Math.round((c & 0xff) * b);
        out.setRGB(x, y, (a << 24) | (cr << 16) | (cg << 8) | cb);
      }
    }
    return out;
  }

  // The overlay's colours: Settings.CREAM_COLOR and GOLD_COLOR (J:core/Settings.java:123, 128, libGDX's RGBA8888 ints) and
  // HudOverlay.DIM.
  static final com.badlogic.gdx.graphics.Color CREAM = new com.badlogic.gdx.graphics.Color(-597249);
  static final com.badlogic.gdx.graphics.Color GOLD = new com.badlogic.gdx.graphics.Color(-272084481);
  static final com.badlogic.gdx.graphics.Color DIM = HudOverlay.DIM;

  static java.awt.Color awt(com.badlogic.gdx.graphics.Color c, float a) {
    return new java.awt.Color(c.r, c.g, c.b, a);
  }

  static void render(String[] a) throws Exception {
    String out = a[1];
    int width = a.length > 3 ? Integer.parseInt(a[2]) : 1280;
    int height = a.length > 3 ? Integer.parseInt(a[3]) : 720;
    String json = a.length > 4 ? a[4] : MADE_UP;
    WPanel wp = WPanel.parse(new JsonParser().parse(json).getAsJsonObject().get("w"));
    if (wp == null) {
      throw new IllegalArgumentException("not a well-formed w payload: " + json);
    }
    float s = Math.min(width / 1920.0F, height / 1080.0F);  // Settings.scale for a 16:9 window
    float k = s * HudOverlay.FONT_SCALE;
    // The overlay's placement (HudOverlay.render, out of combat: no intents to clear; over a screen, the map's, the
    // log panel is not drawn and the panel takes the top of the left column).
    float anchor = Math.min(height * 0.85F, height - 160.0F * s);
    float right = 24.0F * s + WPanel.width() * k;
    WPanel.Layout l = wp.layout(right, anchor, k);
    BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
    Graphics2D g = img.createGraphics();
    g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
    g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
    g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
    g.setColor(new java.awt.Color(0.16F, 0.20F, 0.24F));  // a stand-in for the game behind the panel
    g.fillRect(0, 0, width, height);
    g.setColor(new java.awt.Color(0.10F, 0.10F, 0.12F));  // the top bar
    g.fillRect(0, 0, width, Math.round(64 * s));
    // The map screen's legend where the game draws it (J:map/Legend.java:18-19, 143-144: legend2.png centred on
    // (1670 xScale, 600 yScale), scaled by Settings.scale and yScale): on the right, where the panel stood until
    // version 15.
    BufferedImage legend = image("images/ui/map/legend2.png");
    float lx = 1670.0F * width / 1920.0F;
    float ly = 600.0F * height / 1080.0F;
    g.drawImage(legend, Math.round(lx - 256 * s), Math.round(height - (ly + 400 * s)), Math.round(512 * s), Math.round(800 * s), null);
    // The box: the tips' parchment (tipTop, tipMid, tipBot) as HudOverlay.drawBox stretches it, its shadow first.
    BufferedImage top = image("images/ui/tip/tipTop.png");
    BufferedImage mid = image("images/ui/tip/tipMid.png");
    BufferedImage bot = image("images/ui/tip/tipBot.png");
    float edge = Math.min(32.0F * s, l.h / 2.0F);
    box(g, tint(top, 0, 0, 0, 0.425F), tint(mid, 0, 0, 0, 0.425F), tint(bot, 0, 0, 0, 0.425F), l.x + 9 * s, l.y - 14 * s, l.w, l.h,
        edge, height);
    box(g, tint(top, 1, 1, 1, 0.85F), tint(mid, 1, 1, 1, 0.85F), tint(bot, 1, 1, 1, 0.85F), l.x, l.y, l.w, l.h, edge, height);
    // The value's row (the header font: Kreon-Bold at the panel's size), the range's labels (Kreon-Regular).
    Font head = font("font/Kreon-Bold.ttf", 23.0F * k);
    Font body = font("font/Kreon-Regular.ttf", 22.0F * k);
    g.setFont(head);
    FontMetrics fm = g.getFontMetrics();
    String lab = wp.label() + " ";
    float base = height - l.midY + 0.5F * capHeight(head, g);  // the value centred on the row's middle
    g.setColor(awt(CREAM, 1));
    g.drawString(lab, l.textX, base);
    g.setColor(awt(GOLD, 1));
    g.drawString(wp.text(), l.textX + fm.stringWidth(lab), base);
    g.setFont(body);
    fm = g.getFontMetrics();
    g.setColor(awt(DIM, 1));
    float cap = capHeight(body, g);
    g.drawString(wp.hiText(), l.labelX - fm.stringWidth(wp.hiText()), height - l.cy1 + 0.5F * cap);
    g.drawString(wp.loText(), l.labelX - fm.stringWidth(wp.loText()), height - l.cy0 + 0.5F * cap);
    float thick = Math.max(1.0F, 2.5F * s);
    g.setColor(awt(DIM, 0.45F));
    for (float mx : l.marks) {
      g.fillRect(Math.round(mx - 0.3F * thick), Math.round(height - (l.cy1 + 4 * s)), Math.max(1, Math.round(0.6F * thick)),
          Math.round(l.cy1 - l.cy0 + 8 * s));
    }
    g.setColor(awt(CREAM, 1));
    g.setStroke(new BasicStroke(thick, BasicStroke.CAP_SQUARE, BasicStroke.JOIN_MITER));
    for (int i = 1; i < l.px.length; i++) {
      g.draw(new Line2D.Float(l.px[i - 1], height - l.py[i - 1], l.px[i], height - l.py[i]));
    }
    int last = l.px.length - 1;
    float d = 3.0F * thick;
    g.setColor(awt(GOLD, 1));
    g.fillRect(Math.round(l.px[last] - d / 2), Math.round(height - l.py[last] - d / 2), Math.round(d), Math.round(d));
    g.dispose();
    ImageIO.write(img, "png", new File(out));
    System.out.println("hud render: " + out + " (" + width + "x" + height + ", scale " + s + "): " + wp.describe());
  }

  /** The height of a capital in {@code f} (the glyph H's bounds): what the overlay's {@code getCapHeight} is. */
  static float capHeight(Font f, Graphics2D g) {
    return (float) f.createGlyphVector(g.getFontRenderContext(), "H").getVisualBounds().getHeight();
  }

  static void box(Graphics2D g, BufferedImage top, BufferedImage mid, BufferedImage bot, float x, float y, float w, float h,
      float edge, int height) {
    // libGDX's y is up from the bottom; java.awt's down from the top.
    g.setComposite(AlphaComposite.SrcOver);
    g.drawImage(top, Math.round(x), Math.round(height - (y + h)), Math.round(w), Math.round(edge), null);
    g.drawImage(mid, Math.round(x), Math.round(height - (y + h - edge)), Math.round(w), Math.round(Math.max(0, h - 2 * edge)), null);
    g.drawImage(bot, Math.round(x), Math.round(height - (y + edge)), Math.round(w), Math.round(edge), null);
  }
}
