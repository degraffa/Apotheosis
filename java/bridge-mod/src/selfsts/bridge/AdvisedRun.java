package selfsts.bridge;

import com.badlogic.gdx.graphics.Texture;
import com.evacipated.cardcrawl.modthespire.lib.SpireEnum;
import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.helpers.ImageMaster;
import com.megacrit.cardcrawl.screens.mainMenu.MainMenuPanelButton;
import com.megacrit.cardcrawl.screens.mainMenu.MenuPanelScreen;
import java.lang.reflect.Field;

/**
 * The advised run as a mode of the main menu (version 24; a local addition, 2026-12-05: the user, "game freezes upon
 * a win too, it would be nice to have access to the main menu/proceed option as normal. Perhaps in the mod the
 * assist/agent mode can be a game mode like standard/daily").
 *
 * <p>Before, launch closed the game as soon as the agent reported the run's end, over the victory or the death
 * screen. Now the game stays (launch {@code --stay}, the default with {@code --advise}): the run's end screens and the
 * main menu are the game's own, and the agent waits at the main menu. While it waits it says so on the overlay's port
 * ({@code {"menu": {"title", "text"}}}, twice a second: {@link #accept}), and the Play screen then shows a fourth
 * panel beside Standard, Daily Climb and Custom: the advised run. A click there is counted ({@link #requests}), the
 * count goes to the agent in CommunicationMod's message of the main menu ({@code selfsts_menu.requests}: {@link
 * MenuState}), and the agent starts the run as it started the first (CommunicationMod's {@code start}: the job's
 * character and ascension, a new seed) and follows it.
 *
 * <p>Without an agent that waits (no packet within {@link #READY_NANOS}: another run mode, the agent gone) the Play
 * screen is the game's own, three panels where they always were. A run started any other way (Standard, Daily Climb,
 * Custom, a saved run continued) is not followed: the agent waits for the main menu again.
 *
 * <p>The game's own classes are patched in three places, each a postfix that does nothing for the game's own panels:
 * the Play screen's panels ({@link Panels}), a panel's label ({@link Label}) and its click ({@link Click}). The
 * click's enum value is ModTheSpire's ({@link #ADVISED}).
 */
public class AdvisedRun {
  @SpireEnum public static MainMenuPanelButton.PanelClickResult ADVISED;

  /** How long after the agent's last menu packet the panel is offered. */
  static final long READY_NANOS = 2_500_000_000L;
  /** The panels' spacing with four of them (the game's three stand 450 apart). */
  static final float GAP = 440.0F;

  private static volatile long readyAt;
  private static volatile String title = "Advised";
  private static volatile String text = "Play with the network's suggestions.";
  /** The clicks on the panel so far: the agent starts a run at each ({@code selfsts_menu.requests}). */
  static volatile int requests;

  /** Whether an agent waits at the main menu for the next advised run. */
  static boolean ready() {
    long at = readyAt;
    return at != 0 && System.nanoTime() - at <= READY_NANOS;
  }

  /** The agent's menu packet ({@code {"title", "text"}}, both optional): it waits. False when malformed. */
  static boolean accept(JsonElement e) {
    try {
      JsonObject o = e.getAsJsonObject();
      if (o.has("title") && o.get("title").isJsonPrimitive()) {
        String s = o.get("title").getAsString();
        if (!s.isEmpty() && s.length() <= 24) {
          title = s;
        }
      }
      if (o.has("text") && o.get("text").isJsonPrimitive()) {
        String s = o.get("text").getAsString();
        if (s.length() <= 200) {
          text = s;
        }
      }
      readyAt = System.nanoTime();
      return true;
    } catch (Exception ex) {
      return false;
    }
  }

  private static Object get(MainMenuPanelButton b, String name) {
    try {
      Field f = MainMenuPanelButton.class.getDeclaredField(name);
      f.setAccessible(true);
      return f.get(b);
    } catch (ReflectiveOperationException e) {
      return null;
    }
  }

  private static void set(MainMenuPanelButton b, String name, Object value) {
    try {
      Field f = MainMenuPanelButton.class.getDeclaredField(name);
      f.setAccessible(true);
      f.set(b, value);
    } catch (ReflectiveOperationException e) {
      System.err.println("selfsts advised run: no field " + name + " (" + e + ")");
    }
  }

  private static boolean advised(MainMenuPanelButton b) {
    return ADVISED != null && get(b, "result") == ADVISED;
  }

  /** The Play screen's panels: with an agent waiting, the advised run's as the fourth, the four spaced evenly. */
  @SpirePatch(clz = MenuPanelScreen.class, method = "initializePanels")
  public static class Panels {
    public static void Postfix(MenuPanelScreen __instance) {
      try {
        // (The screen's kind by reflection: the mod is built without parameter names, which a captured field needs.)
        Field f = MenuPanelScreen.class.getDeclaredField("screen");
        f.setAccessible(true);
        if (f.get(__instance) != MenuPanelScreen.PanelScreen.PLAY || ADVISED == null || !ready()) {
          return;
        }
        float y = Settings.HEIGHT / 2.0F;
        float gap = GAP * Settings.scale;
        int n = __instance.panels.size() + 1;
        float x0 = Settings.WIDTH / 2.0F - gap * (n - 1) / 2.0F;
        for (int i = 0; i < n - 1; i++) {
          __instance.panels.get(i).hb.move(x0 + i * gap, y);
        }
        __instance.panels.add(new MainMenuPanelButton(ADVISED, MainMenuPanelButton.PanelColor.BLUE, x0 + (n - 1) * gap, y));
      } catch (Throwable e) {  // the Play screen is the game's: never broken over the fourth panel
        System.err.println("selfsts advised run: no panel after " + e);
      }
    }
  }

  /** The advised run's panel: its name, what it is, and a picture of the game's (the statistics' book). */
  @SpirePatch(clz = MainMenuPanelButton.class, method = "setLabel")
  public static class Label {
    public static void Postfix(MainMenuPanelButton __instance) {
      if (!advised(__instance)) {
        return;
      }
      set(__instance, "header", title);
      set(__instance, "description", text);
      Texture img = ImageMaster.P_STAT_CHAR;
      set(__instance, "portraitImg", img);
      set(__instance, "panelImg", ImageMaster.MENU_PANEL_BG_BLUE);
    }
  }

  /** A click on the advised run's panel: counted, and the run starts with the human playing or the network, as the launch says. */
  @SpirePatch(clz = MainMenuPanelButton.class, method = "buttonEffect")
  public static class Click {
    public static void Postfix(MainMenuPanelButton __instance) {
      if (!advised(__instance)) {
        return;
      }
      Advisor.autoplay = !"off".equalsIgnoreCase(System.getProperty(Advisor.AUTOPLAY_PROPERTY, "on"));
      HudOverlay.forget();  // (version 27: the last run's win-probability panel is not the next run's)
      requests++;
    }
  }

  /**
   * CommunicationMod's message outside a run (the main menu) with {@code selfsts_menu}: {@code {"requests": n,
   * "version": v}}. A message of a run is left as it is ({@link RngStatePatch} adds to its state).
   */
  @SpirePatch(cls = "communicationmod.GameStateConverter", method = "getCommunicationState")
  public static class MenuState {
    public static String Postfix(String __result) {
      try {
        if (__result == null || __result.contains("\"game_state\"")) {
          return __result;
        }
        JsonObject o = new JsonParser().parse(__result).getAsJsonObject();
        JsonObject m = new JsonObject();
        m.addProperty("requests", requests);
        m.addProperty("version", RngStatePatch.VERSION);
        o.add("selfsts_menu", m);
        return o.toString();
      } catch (Throwable e) {
        return __result;
      }
    }
  }
}
